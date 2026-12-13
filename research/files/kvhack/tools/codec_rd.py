"""CPU study: at equal torch.save bytes, does any KV codec beat the current one (v5: centring + Hadamard +
Lloyd-Max + zlib Huffman)?

The stand-in model is Qwen/Qwen3-0.6B (same 8 KV heads and head_dim 128 as Qwen3-8B, 28 instead of 36 layers),
so the numbers only screen ideas; they are not a leaderboard prediction.

Pipeline per item, all on CPU in one process:
  1. prefill the chat prefix + context (harness agnostic layout), keep the full K/V cache;
  2. score every context slot with the v5 reconstruction score (teacher-forced re-read of the context);
  3. rank the slots inside each layer and keep the top `--keep` fraction as two tiers (5 % / 15 %, as in v5);
  4. feed the question + template tail through the uncompressed cache and take the real follow-up queries;
  5. dump the kept K (post- and pre-RoPE), V, the queries and the exact reference attention output;
  6. encode the same kept set with every codec, measure torch.save bytes, decode, and measure the relative
     L2 error of the attention output.

Stage 1-5 is slow (model forwards); stage 6 is pure tensor work and can be rerun from the dump with --stage analyze.

    OMP_NUM_THREADS=2 nice -n 10 uv run --with pyarrow python kvhack/tools/codec_rd.py --out .runs/codec_rd/report.json

The dump lives in --kvdir (default .runs/codec_rd/kv) and is gitignored; nothing is written inside the repo tree
except the JSON report named by --out.
"""
import argparse
import gc
import importlib.util
import io
import json
import lzma
import math
import os
import random
import sys
import time
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

torch.set_num_threads(2)

HERE = os.path.dirname(os.path.abspath(__file__))
V5 = os.path.join(HERE, os.pardir, "solutions", "v5.py")
HD = 128
SINK = 4      # first tokens of the context are always kept (v5)
TAILK = 16    # last tokens of the context are always kept (v5)
TIER_FRACS = (0.05, 0.15)  # v5 default: top 5 % at the tier-1 bit width, next 15 % at tier-2, rest evicted


def load_v5():
    spec = importlib.util.spec_from_file_location("kvh_v5", V5)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v5 = load_v5()
HAD = v5.hadamard(HD)  # deterministic Hadamard rotation, [128, 128]
LM = v5.LM_LEVELS


# ------------------------------------------------------------------------------------------------------------
# data


def load_items(parquet, tasks, seed="kvh", skip=0, per_task=1):
    """Same selection rule as kvhack/harness.py load_items: shuffle per task with Random(f"{seed}-{L}-{t}")."""
    import pyarrow.parquet as pq
    rows = pq.read_table(parquet).to_pylist()
    out = []
    for t in tasks:
        sel = [r for r in rows if r["task"] == t]
        random.Random(f"{seed}-4096-{t}").shuffle(sel)
        for i, r in enumerate(sel[skip:skip + per_task]):
            out.append(dict(r, id=f"4096-{t}-{skip + i}"))
    return out


# ------------------------------------------------------------------------------------------------------------
# entropy coders: every stream is packed symbols (uint8) -> uint8 tensor of compressed bytes.
# A Python bytes object must not go into the payload: torch.save (pickle protocol 2) writes it as a latin-1
# string and every byte above 127 costs two bytes on the way out (v5 note).

LZ_FILTERS = {
    "l0": [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "lc": 0, "lp": 0, "pb": 0}],
    "l2": [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "lc": 3, "lp": 0, "pb": 2}],
    "l4": [{"id": lzma.FILTER_LZMA1, "preset": 9 | lzma.PRESET_EXTREME, "lc": 0, "lp": 0, "pb": 0}],
}
CODERS = ("h", "d", "l0", "l2", "l4")


def pack_dense(q, per):
    w = 8 // per
    q = q.reshape(-1)
    pad = (-q.numel()) % per
    if pad:
        q = torch.cat([q, q.new_zeros(pad)])
    q = q.view(-1, per).to(torch.int32)
    shifts = torch.arange(per, dtype=torch.int32) * w
    return (q << shifts).sum(1).to(torch.uint8)


def unpack_dense(p, per, numel):
    w = 8 // per
    shifts = torch.arange(per, dtype=torch.int32) * w
    return ((p.to(torch.int32)[:, None] >> shifts) & ((1 << w) - 1)).reshape(-1)[:numel].to(torch.uint8)


def pack_bits(q, b):
    q = q.reshape(-1)
    pad = (-q.numel()) % 8
    if pad:
        q = torch.cat([q, q.new_zeros(pad)])
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8)
    return torch.stack([(((q >> j) & 1).view(-1, 8) * w).sum(1, dtype=torch.uint8) for j in range(b)])


def unpack_bits(p, b, numel):
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8)
    q = torch.zeros(p.shape[1] * 8, dtype=torch.uint8)
    for j in range(b):
        q |= (((p[j][:, None] & w) > 0).to(torch.uint8) << j).view(-1)
    return q[:numel]


def symbols(q, b):
    """Split a b-bit code word into packable byte streams: one stream when b divides 8, sign + magnitude otherwise."""
    if b in (1, 2, 4, 8):
        return [pack_dense(q, 8 // b)]
    half = 1 << (b - 1)
    sign = (q >= half).to(torch.uint8)
    mag = torch.where(q >= half, q - half, half - 1 - q).to(torch.uint8)
    return [pack_bits(sign, 1), pack_dense(mag, 8 // (b - 1))]


def unsymbols(streams, b, numel):
    if b in (1, 2, 4, 8):
        return unpack_dense(streams[0], 8 // b, numel)
    half = 1 << (b - 1)
    sign = unpack_bits(streams[0].view(1, -1), 1, numel).bool()
    mag = unpack_dense(streams[1], 8 // (b - 1), numel)
    return torch.where(sign, mag + half, half - 1 - mag).to(torch.uint8)


def compress(raw, coder):
    if coder == "n":
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    if coder == "h":
        c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_HUFFMAN_ONLY)
    elif coder == "d":
        c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_DEFAULT_STRATEGY)
    elif coder in LZ_FILTERS:
        return torch.frombuffer(bytearray(lzma.compress(raw, format=lzma.FORMAT_RAW,
                                                        filters=LZ_FILTERS[coder])), dtype=torch.uint8)
    else:
        raise ValueError(coder)
    return torch.frombuffer(bytearray(c.compress(raw) + c.flush()), dtype=torch.uint8)


def decompress(buf, coder, n):
    raw = buf.cpu().numpy().tobytes()
    if coder == "n":
        out = raw
    elif coder in ("h", "d"):
        out = zlib.decompress(raw, -15)
    else:
        out = lzma.decompress(raw, format=lzma.FORMAT_RAW, filters=LZ_FILTERS[coder])
    t = torch.frombuffer(bytearray(out), dtype=torch.uint8)
    return t[:n]


def encode_symbols(q, b, coder):
    ss = symbols(q, b)
    return [compress(s.numpy().tobytes(), coder) for s in ss]


def stream_sizes(b, numel):
    if b in (1, 2, 4, 8):
        per = 8 // b
        return [(numel + per - 1) // per]
    return [(numel + 7) // 8, (numel + (8 // (b - 1)) - 1) // (8 // (b - 1))]


def decode_symbols(bufs, b, numel, coder):
    ss = [decompress(buf, coder, n) for buf, n in zip(bufs, stream_sizes(b, numel))]
    return unsymbols(ss, b, numel)


# ------------------------------------------------------------------------------------------------------------
# quantisers


def lm_levels(b):
    pos = torch.tensor(LM[b], dtype=torch.float32)
    lev = torch.cat([-pos.flip(0), pos])
    return lev, (lev[1:] + lev[:-1]) / 2


def gauss_unbias(b):
    """1 / sqrt(E[level^2]) for the unit-Gaussian Lloyd-Max codebook: multiplying the reconstruction by it keeps
    the expected squared norm, i.e. removes the MSE shrink of the quantiser (TurboQuant's unbiased scaling)."""
    if b not in LM:
        return 1.0
    lev, cuts = lm_levels(b)
    edges = torch.cat([torch.tensor([-1e9]), cuts, torch.tensor([1e9])])
    from torch.distributions import Normal
    n = Normal(0.0, 1.0)
    p = n.cdf(edges[1:]) - n.cdf(edges[:-1])
    return float(1.0 / (p * lev.pow(2)).sum().sqrt())


def q_lloyd(x, b, rms8=False):
    """Per-row Lloyd-Max with a per-row RMS scale (v5 quant_rows, same tables); 8-bit rows use v5's uniform
    min/max fallback, because v5 only has Lloyd-Max tables up to 4 bits."""
    if b not in LM:
        lo = x.amin(1, keepdim=True)
        sc = (x.amax(1, keepdim=True) - lo).clamp_min(1e-6) / (2 ** b - 1)
        q = ((x - lo) / sc).round().clamp(0, 2 ** b - 1).to(torch.uint8)
        return q, dict(lo=lo.half(), sc=sc.half())
    rms = x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6)
    if rms8:
        code = ((rms.log2() + 10) * 16).round().clamp(0, 255).to(torch.uint8)
        rms_f = torch.exp2(code.float() / 16 - 10)
        stored = code
    else:
        stored = rms.half()
        rms_f = stored.float()
    _, cuts = lm_levels(b)
    return torch.bucketize(x / rms_f, cuts).to(torch.uint8), dict(rms=stored)


def dq_lloyd(q, d, b):
    if "lo" in d:
        return q.float() * d["sc"].float() + d["lo"].float()
    lev, _ = lm_levels(b)
    r = d["rms"]
    r = torch.exp2(r.float() / 16 - 10) if r.dtype == torch.uint8 else r.float()
    return lev[q.long()] * r


def q_channel(x, b):
    """Per-channel (per-dimension) symmetric scale over the rows of one head; KVQuant's per-channel quantiser."""
    sc = x.abs().amax(0, keepdim=True).clamp_min(1e-6) / (2 ** (b - 1) - 1)
    q = (x / sc).round().clamp(-(2 ** (b - 1) - 1), 2 ** (b - 1) - 1)
    return (q + (1 << (b - 1))).to(torch.uint8), sc.half()


def dq_channel(q, sc, b):
    return (q.float() - (1 << (b - 1))) * sc.float()


# ------------------------------------------------------------------------------------------------------------
# model stage: prefill, reconstruction scores, real follow-up queries, exact reference attention


def qk_pre(mod, h, cos, sin):
    """Pre-RoPE and post-RoPE queries/keys for a hidden-state chunk, exactly as Qwen3Attention computes them."""
    b, m = h.shape[0], h.shape[1]
    q = mod.q_norm(mod.q_proj(h).view(b, m, -1, HD)).transpose(1, 2)
    k = mod.k_norm(mod.k_proj(h).view(b, m, -1, HD)).transpose(1, 2)
    c, s = cos[:, None], sin[:, None]
    rot = lambda x: x * c + torch.cat([-x[..., HD // 2:], x[..., :HD // 2]], -1) * s
    return q, k, rot(q), rot(k)


def repeat_prompt(tok, n_ctx):
    text = "\n\nRepeat the previous context exactly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return torch.tensor([tok(text, add_special_tokens=False).input_ids])


@torch.no_grad()
def recon_scores(model, tok, kv, ids, qstride=2, chunk=2048, qsub=512):
    """v5 recon_scores on CPU: every cache key gets the largest attention a reconstruction query puts on it while
    the model teacher-forces a re-read of the context. Two CPU simplifications, both cheap to state: the
    normalising log-sum-exp runs over the cache keys only (not over the causal intra-chunk keys), and every
    `qstride`-th reconstruction query is scored."""
    n = kv[0][0].shape[2]
    L, H = len(kv), kv[0][0].shape[1]
    S = torch.zeros(L, H, n)
    scale = 1.0 / math.sqrt(HD)
    body = ids[:, 3:] if int(ids[0, 0]) == tok.convert_tokens_to_ids("<|im_start|>") else ids
    head = repeat_prompt(tok, n)
    g = model.config.num_attention_heads // H

    def hook(mod, args, kwargs):
        li = mod.layer_idx
        h = kwargs["hidden_states"]
        cos, sin = kwargs["position_embeddings"]
        q = qk_pre(mod, h, cos, sin)[2][0, :, ::qstride]  # [heads, m, 128]
        kc = kv[li][0][0]
        for hh in range(H):
            ks = kc[hh].transpose(0, 1)  # [128, n]
            qs = q[hh * g:(hh + 1) * g].reshape(-1, HD)
            best = None
            for a in range(0, qs.shape[0], qsub):
                lg = (qs[a:a + qsub] @ ks) * scale
                lg -= lg.logsumexp(-1, keepdim=True)
                cur = lg.exp().amax(0)
                best = cur if best is None else torch.maximum(best, cur)
            S[li, hh] = torch.maximum(S[li, hh], best)

    hooks = [lay.self_attn.register_forward_pre_hook(hook, with_kwargs=True) for lay in model.model.layers]
    try:
        for a in range(0, body.shape[1], chunk):
            x = torch.cat([head, body[:, a:a + chunk]], 1)
            cache = DynamicCacheOf(kv)
            pos = torch.arange(n, n + x.shape[1])[None]
            model.model(input_ids=x, position_ids=pos, cache=cache, use_cache=True)
            del cache
    finally:
        for hk in hooks:
            hk.remove()
    return S


def DynamicCacheOf(kv):
    from transformers import DynamicCache
    c = DynamicCache()
    for i, (k, v) in enumerate(kv):
        c.update(k, v, i)
    return c


@torch.no_grad()
def tail_queries(model, kv, tail_ids, n):
    """Post-RoPE queries of the question + template tail, read through the uncompressed cache."""
    got = {}

    def hook(mod, args, kwargs):
        h = kwargs["hidden_states"]
        cos, sin = kwargs["position_embeddings"]
        got[mod.layer_idx] = qk_pre(mod, h, cos, sin)[2][0].clone()

    hooks = [lay.self_attn.register_forward_pre_hook(hook, with_kwargs=True) for lay in model.model.layers]
    try:
        cache = DynamicCacheOf(kv)
        pos = torch.arange(n, n + tail_ids.shape[1])[None]
        model(input_ids=tail_ids, position_ids=pos, cache=cache, use_cache=True, logits_to_keep=1)
        del cache
    finally:
        for hk in hooks:
            hk.remove()
    return [got[i] for i in range(len(kv))]


def keep_set(S, n, keep=0.20, fracs=TIER_FRACS):
    """Rank slots inside each layer (v5 SCOPE=layer), force the sink and the last tokens into tier 1, and return
    per-layer canonical index lists with their tier."""
    S = S.clone()
    S[:, :, :SINK] = float("inf")
    S[:, :, n - TAILK:] = float("inf")
    L, H, _ = S.shape
    unit = H * n
    flat = S.reshape(L, unit)
    order = flat.argsort(1, descending=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(unit).expand_as(order))
    e1 = max(int(round(fracs[0] * unit)), (SINK + TAILK) * unit // n)
    e2 = max(int(round((fracs[0] + fracs[1]) * unit)), e1)
    assert e2 <= int(round(keep * unit)), (e2, keep * unit)
    tiers = []
    for l in range(L):
        r = ranks[l]
        idx = torch.nonzero(r < e2).flatten()  # canonical order: head-major, token ascending
        tiers.append(dict(idx=idx, tier=(r[idx] >= e1).long()))
    return tiers


def attn_out(q, K, V, head, H, g):
    """Attention output of every query head over its KV head's kept rows. q [H*g, T, 128], K/V [m, 128]."""
    outs = []
    scale = 1.0 / math.sqrt(HD)
    for h in range(H):
        rows = torch.nonzero(head == h).flatten()
        for j in range(h * g, (h + 1) * g):
            p = ((q[j] @ K[rows].T) * scale).softmax(-1)
            outs.append(p @ V[rows])
    return torch.stack(outs)


def rel_err(out, ref):
    num = (out - ref).pow(2).sum(-1).sqrt()
    den = ref.pow(2).sum(-1).sqrt().clamp_min(1e-12)
    return (num / den)  # [heads, T]


@torch.no_grad()
def build_item(model, tok, item, args, out):
    from transformers import DynamicCache
    sep = "\u2063KVHSPLIT\u2063"
    msgs = [{"role": "user", "content": item["context"] + sep + item["question"]}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = prompt.split(sep)
    ctx = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids
    tail = tok(post + item["answer_prefix"], return_tensors="pt", add_special_tokens=False).input_ids
    n = ctx.shape[1]
    L, H = len(model.model.layers), model.config.num_key_value_heads
    t0 = time.time()

    kpre = [None] * L
    pe = {}

    def hook(mod, args_, kwargs):
        h = kwargs["hidden_states"]
        cos, sin = kwargs["position_embeddings"]
        q, k, qr, kr = qk_pre(mod, h, cos, sin)
        kpre[mod.layer_idx] = k[0].clone()  # pre-RoPE, [H, n, 128]
        if not pe:
            pe["cos"], pe["sin"] = cos[0].clone(), sin[0].clone()

    hooks = [lay.self_attn.register_forward_pre_hook(hook, with_kwargs=True) for lay in model.model.layers]
    cache = DynamicCache()
    model(input_ids=ctx, cache=cache, use_cache=True, logits_to_keep=1)
    for hk in hooks:
        hk.remove()
    kv = [(lay.keys, lay.values) for lay in cache.layers]
    t_pre = time.time()
    S = recon_scores(model, tok, kv, ctx, qstride=args.qstride)
    t_score = time.time()
    tiers = keep_set(S, n, args.keep)
    Q = tail_queries(model, kv, tail, n)
    T = Q[0].shape[1]
    t_tail = time.time()

    kpost, vpost, kpre_kept, heads, tier, toks = [], [], [], [], [], []
    ref = []
    for l in range(L):
        idx, tr = tiers[l]["idx"], tiers[l]["tier"]
        hh, tt = idx // n, idx % n
        # one row per kept (head, token) slot, in canonical head-major order
        kp = kv[l][0][0][hh, tt].contiguous()
        vp = kv[l][1][0][hh, tt].contiguous()
        kpost.append(kp)
        vpost.append(vp)
        kpre_kept.append(kpre[l][hh, tt].contiguous())
        heads.append(hh)
        tier.append(tr)
        toks.append(tt)
        ref.append(attn_out(Q[l], kpost[-1], vpost[-1], hh, H, model.config.num_attention_heads // H))
    del kv, cache, kpre
    gc.collect()
    t_ref = time.time()
    payload = dict(
        kpost=torch.stack(kpost).numpy(), vpost=torch.stack(vpost).numpy(),
        kpre=torch.stack(kpre_kept).numpy(), head=torch.stack(heads).numpy(), tier=torch.stack(tier).numpy(),
        tok=torch.stack(toks).numpy(),
        q=torch.stack(Q).numpy(), ref=torch.stack(ref).numpy(), cos=pe["cos"].numpy(), sin=pe["sin"].numpy(),
        meta=np.frombuffer(json.dumps(dict(id=item["id"], task=item["task"], n=n, H=H, T=T, ctx_len=n,
                                           tail_len=int(tail.shape[1]), keep=args.keep,
                                           qstride=args.qstride)).encode(), dtype=np.uint8))
    np.savez(out, **payload)
    del payload, kpost, vpost, kpre_kept, ref, Q, S, tiers
    gc.collect()
    return dict(id=item["id"], task=item["task"], n=n, T=T, t_prefill=t_pre - t0, t_score=t_score - t_pre,
                t_tail=t_tail - t_score, t_ref=t_ref - t_tail, out=out)


# ------------------------------------------------------------------------------------------------------------
# codecs. Every codec sees the same kept set, the same two tiers and the same bit widths (b1 for the top 5 %,
# b2 for the next 15 %); bytes are always len(torch.save(payload)). Kept slots are a *set*: attention is
# order-invariant, so no codec stores positions -- except the pre-RoPE one, which needs them for RoPE.


def head_means(x, head, H):
    cnt = torch.bincount(head, minlength=H).clamp_min(1).float()
    return torch.zeros(H, HD).index_add_(0, head, x) / cnt[:, None]


def haar(seed, l):
    g = torch.Generator().manual_seed(seed * 1000 + l)
    q, r = torch.linalg.qr(torch.randn(HD, HD, generator=g))
    return q * torch.sign(torch.diagonal(r)).unsqueeze(0)


class RowCodec:
    """Per-row scalar quantisation of the kept rows with an optional per-head mean removal and a fixed rotation."""

    def __init__(self, name, center, rot, scale="row", coder="h", unbias=False):
        self.name, self.center, self.rot, self.scale, self.coder, self.unbias = (
            name, center, rot, scale, coder, unbias)

    def rot_mat(self, l, seed):
        return HAD if self.rot == "had" else haar(seed, l)  # deterministic per (layer, seed)

    def enc_rows(self, x, b):
        q, store = q_lloyd(x, b, rms8=(self.scale == "row8"))
        return dict(store=store, q=encode_symbols(q, b, self.coder))

    def dec_rows(self, d, b, m):
        q = decode_symbols(d["q"], b, m * HD, self.coder).view(m, HD)
        out = dq_lloyd(q, d["store"], b)
        return out * gauss_unbias(b) if self.unbias else out

    def encode(self, it, b1, b2, seed):
        H = it["H"]
        layers = []
        for l in range(it["k"].shape[0]):
            head, tier = it["head"][l], it["tier"][l]
            ent = {}
            for name, x in (("k", it["k"][l]), ("v", it["v"][l])):
                if self.center:
                    mu = head_means(x, head, H)
                    x = x - mu[head]
                    ent["m" + name] = mu.half()
                if self.rot != "none":
                    x = x @ self.rot_mat(l, seed)
                ent[name] = [self.enc_rows(x[tier == j], b) for j, b in enumerate((b1, b2))]
            layers.append(ent)
        return dict(cfg=torch.tensor([b1, b2]), seed=torch.tensor([seed]), layers=layers)

    def decode(self, p, it):
        b1, b2 = int(p["cfg"][0]), int(p["cfg"][1])
        H = it["H"]
        kh, vh = torch.zeros_like(it["k"]), torch.zeros_like(it["v"])
        for l, ent in enumerate(p["layers"]):
            head, tier = it["head"][l], it["tier"][l]
            for name, out in (("k", kh), ("v", vh)):
                x = torch.zeros(it["k"].shape[1], HD)
                for j, b in enumerate((b1, b2)):
                    x[tier == j] = self.dec_rows(ent[name][j], b, int((tier == j).sum()))
                if self.rot != "none":
                    x = x @ self.rot_mat(l, int(p["seed"][0])).T
                if self.center:
                    x = x + ent["m" + name].float()[head]
                out[l] = x
        return kh, vh


class KVQCodec:
    """KVQuant-style: K quantised before RoPE with one symmetric scale per (head, dimension), V after RoPE with
    the same per-channel scales; the kept positions are stored because RoPE needs them at decode time."""

    name = "kvq"

    def __init__(self, coder="h"):
        self.coder = coder

    def encode(self, it, b1, b2, seed):
        H, n = it["H"], it["n"]
        layers = []
        for l in range(it["kpre"].shape[0]):
            head, tier = it["head"][l], it["tier"][l]
            ent = {}
            for name, x in (("k", it["kpre"][l]), ("v", it["v"][l])):
                ent[name] = []
                for j, b in enumerate((b1, b2)):
                    m, hh = x[tier == j], head[tier == j]
                    sc = torch.zeros(H, HD)
                    qs = []
                    for h in range(H):
                        if not bool((hh == h).any()):
                            qs.append([])
                            continue
                        q, s = q_channel(m[hh == h], b)
                        sc[h] = s[0]
                        qs.append(encode_symbols(q, b, self.coder))
                    ent[name].append(dict(sc=sc.half(), q=qs))
            mask = torch.zeros(H, (n + 7) // 8, dtype=torch.uint8)
            pos = torch.nonzero(tier >= 0).flatten()
            for h, t in zip((pos // n).tolist(), (pos % n).tolist()):
                mask[h, t // 8] |= 1 << (t % 8)
            ent["pos"] = mask
            layers.append(ent)
        return dict(cfg=torch.tensor([b1, b2]), layers=layers)

    def decode(self, p, it):
        b1, b2 = int(p["cfg"][0]), int(p["cfg"][1])
        H = it["H"]
        kh, vh = torch.zeros_like(it["k"]), torch.zeros_like(it["v"])
        cos, sin = it["cos"], it["sin"]
        for l, ent in enumerate(p["layers"]):
            head, tier, tok = it["head"][l], it["tier"][l], it["tok"][l]
            for name, out in (("k", kh), ("v", vh)):
                x = torch.zeros(it["kpre"].shape[1], HD)
                for j, b in enumerate((b1, b2)):
                    d = ent[name][j]
                    cnt = torch.bincount(head[tier == j], minlength=H)
                    q = torch.cat([decode_symbols(d["q"][h], b, int(cnt[h]) * HD, self.coder)
                                   for h in range(H) if int(cnt[h])])
                    x[tier == j] = (q.view(-1, HD).float() - (1 << (b - 1))) * d["sc"].float()[head[tier == j]]
                if name == "k":
                    c, s = cos[tok], sin[tok]
                    x = x * c + torch.cat([-x[..., HD // 2:], x[..., :HD // 2]], -1) * s
                out[l] = x
        return kh, vh


def pca_q(x, b):
    """PCA components are variance-normalised per head, so the scale is fixed: Lloyd-Max up to 4 bits, a unit
    grid (step 1/16) above, which needs no per-row scale at all."""
    if b in LM:
        return q_lloyd(x, b)[0]
    lim = 2 ** (b - 1) - 1
    return ((x * 16).round().clamp(-lim, lim) + lim + 1).to(torch.uint8)


def pca_dq(q, b):
    if b in LM:
        lev, _ = lm_levels(b)
        return lev[q.long()]
    lim = 2 ** (b - 1) - 1
    return (q.float() - lim - 1) / 16


class PCACodec:
    """Per-head PCA fitted on the kept rows, the basis stored (fp16), bits allocated per component by variance."""

    name = "pca"

    def __init__(self, free_basis=False):
        self.free_basis = free_basis

    @staticmethod
    def bit_map(sig, bavg):
        bm = (bavg + torch.log2(sig.clamp_min(1e-8) / sig.clamp_min(1e-8).log().mean().exp())).round().clamp(0, 8).long()
        budget = int(round(bavg * HD))
        for _ in range(8192):
            tot = int(bm.sum())
            if tot == budget:
                break
            if tot > budget:
                cand = (bm > 0).nonzero().flatten()
                bm[cand[torch.argmax(sig[cand])]] -= 1
            else:
                cand = (bm < 8).nonzero().flatten()
                bm[cand[torch.argmax(sig[cand])]] += 1
        return bm

    def encode(self, it, b1, b2, seed):
        H = it["H"]
        layers = []
        for l in range(it["k"].shape[0]):
            head, tier = it["head"][l], it["tier"][l]
            ent = {}
            for name, x in (("k", it["k"][l]), ("v", it["v"][l])):
                mu = head_means(x, head, H)
                u, sig = torch.zeros(H, HD, HD), torch.zeros(H, HD)
                for h in range(H):
                    _, sv, vt = torch.linalg.svd(x[head == h] - mu[h], full_matrices=True)
                    u[h] = vt.T
                    sv2 = torch.zeros(HD)
                    sv2[:sv.numel()] = sv
                    sig[h] = (sv2 / math.sqrt(max(1, int((head == h).sum()) - 1))).clamp_min(1e-8)
                codes = []
                for j, b in enumerate((b1, b2)):
                    bm = self.bit_map(sig.mean(0), b)
                    per_head = []
                    for h in range(H):
                        sel = (head == h) & (tier == j)
                        xh = ((x[sel] - mu[h]) @ u[h]) / sig[h]
                        streams = {}
                        for bb in bm.unique().tolist():
                            if bb == 0:
                                continue
                            cols = torch.nonzero(bm == bb).flatten()
                            streams[int(bb)] = [cols.to(torch.uint8)] + encode_symbols(pca_q(xh[:, cols], int(bb)),
                                                                                        int(bb), "h")
                        per_head.append(streams)
                    codes.append(dict(bm=bm.to(torch.uint8), q=per_head))
                ent[name] = dict(mu=mu.half(), u=u.half(), sig=sig.half(), codes=codes)
            layers.append(ent)
        return dict(cfg=torch.tensor([b1, b2]), layers=layers)

    def decode(self, p, it):
        b1, b2 = int(p["cfg"][0]), int(p["cfg"][1])
        H = it["H"]
        kh, vh = torch.zeros_like(it["k"]), torch.zeros_like(it["v"])
        for l, ent in enumerate(p["layers"]):
            head, tier = it["head"][l], it["tier"][l]
            for name, out in (("k", kh), ("v", vh)):
                d = ent[name]
                x = torch.zeros(it["k"].shape[1], HD)
                for j, b in enumerate((b1, b2)):
                    for h in range(H):
                        sel = (head == h) & (tier == j)
                        if not bool(sel.any()):
                            continue
                        xh = torch.zeros(int(sel.sum()), HD)
                        for bb, streams in d["codes"][j]["q"][h].items():
                            cols = streams[0].long()
                            q = decode_symbols(streams[1:], int(bb), xh.shape[0] * cols.numel(), "h")
                            xh[:, cols] = pca_dq(q.view(xh.shape[0], cols.numel()), int(bb))
                        x[sel] = (xh * d["sig"][h].float()) @ d["u"][h].float().T + d["mu"][h].float()
                out[l] = x
        return kh, vh


# ------------------------------------------------------------------------------------------------------------
# analysis


def load_dump(path):
    z = np.load(path, allow_pickle=False)
    it = {k: torch.from_numpy(z[k]) for k in z.files if k != "meta"}
    it["meta"] = json.loads(bytes(z["meta"]).decode())
    it["H"], it["n"] = it["meta"]["H"], it["meta"]["n"]
    it["k"], it["v"] = it.pop("kpost"), it.pop("vpost")
    it["head"] = it["head"].long()
    return it


def byte_size(payload):
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.tell()


def exact_ref(it):
    """Exact attention output over the kept set: the reference every codec is scored against."""
    q, H = it["q"], it["H"]
    g = q.shape[1] // H
    return [attn_out(q[l], it["k"][l], it["v"][l], it["head"][l], H, g) for l in range(it["k"].shape[0])]


def eval_codec(codec, it, ref, b1, b2, seed=1234, split=True):
    payload = codec.encode(it, b1, b2, seed)
    nbytes = byte_size(payload)
    kh, vh = codec.decode(payload, it)
    q, H = it["q"], it["H"]
    g = q.shape[1] // H
    errs, ek, ev = [], [], []
    for l in range(it["k"].shape[0]):
        head = it["head"][l]
        errs.append(rel_err(attn_out(q[l], kh[l], vh[l], head, H, g), ref[l]).mean().item())
        if split:
            ek.append(rel_err(attn_out(q[l], kh[l], it["v"][l], head, H, g), ref[l]).mean().item())
            ev.append(rel_err(attn_out(q[l], it["k"][l], vh[l], head, H, g), ref[l]).mean().item())
    del payload, kh, vh
    gc.collect()
    return dict(bytes=nbytes, mean=float(np.mean(errs)), worst_layer=float(np.max(errs)),
                k_only=float(np.mean(ek)) if split else None, v_only=float(np.mean(ev)) if split else None)


def interp_at(target, pts):
    """log-error vs log-bytes interpolation between the two configurations bracketing `target` bytes."""
    pts = sorted(pts)
    for b, e in pts:
        if abs(b - target) <= 1e-9:
            return e, (b, b)
    for (b0, e0), (b1, e1) in zip(pts, pts[1:]):
        if b0 <= target <= b1:
            w = 0.0 if b1 == b0 else (math.log(target) - math.log(b0)) / (math.log(b1) - math.log(b0))
            return math.exp(math.log(e0) + w * (math.log(e1) - math.log(e0))), (b0, b1)
    return None, None


def build_codecs(ent_coder):
    return {
        "cur": RowCodec("cur", center=True, rot="had", scale="row", coder="h"),
        "tq": RowCodec("tq", center=False, rot="rand", scale="row", coder="h", unbias=True),
        "kvq": KVQCodec(),
        "pca": PCACodec(),
        "ent": RowCodec("ent", center=True, rot="had", scale="row", coder=ent_coder),
        "rms8": RowCodec("rms8", center=True, rot="had", scale="row8", coder="h"),
    }


def bake_off(items):
    """Pick one lzma/zlib setting on a sample 4-bit stream of the first item, then use it everywhere."""
    x = items[0]["k"][0] @ HAD
    q, _ = q_lloyd(x, 4)
    raw = pack_dense(q, 2).numpy().tobytes()
    sizes = {c: int(compress(raw, c).numel()) for c in CODERS}
    return min(sizes, key=sizes.get), sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["kv", "analyze", "all"])
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--data", default="", help="4096 parquet; downloaded into the HF cache when empty")
    ap.add_argument("--tasks", default="niah_multikey_3,vt,cwe,qa_1")
    ap.add_argument("--seed", default="kvh")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--per-task", type=int, default=1)
    ap.add_argument("--keep", type=float, default=0.20)
    ap.add_argument("--qstride", type=int, default=2)
    ap.add_argument("--kvdir", default=".runs/codec_rd/kv")
    ap.add_argument("--out", default=".runs/codec_rd/report.json")
    ap.add_argument("--only", default="")
    ap.add_argument("--ent-coder", default="auto")
    ap.add_argument("--configs", default="8:2,8:3,8:4,8:5")
    ap.add_argument("--items", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.kvdir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t00 = time.time()

    if a.stage in ("kv", "all"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        data = a.data
        if not data:
            from huggingface_hub import hf_hub_download
            data = hf_hub_download("simonjegou/ruler", "4096/test-00000-of-00001.parquet", repo_type="dataset")
        items = load_items(data, a.tasks.split(","), a.seed, a.skip, a.per_task)
        if a.items:
            items = items[:a.items]
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").eval()
        for item in items:
            path = os.path.join(a.kvdir, item["id"] + ".npz")
            if os.path.exists(path) and not a.force:
                print(f"skip {item['id']} (cached)", flush=True)
                continue
            print("KV " + json.dumps(build_item(model, tok, item, a, path)), flush=True)
        del model
        gc.collect()

    if a.stage in ("analyze", "all"):
        import glob
        dumps = sorted(glob.glob(os.path.join(a.kvdir, "*.npz")))
        items = [load_dump(p) for p in dumps]
        if a.items:
            items = items[:a.items]
        if not items:
            sys.exit("no dumps in " + a.kvdir)
        coder, sizes = bake_off(items)
        if a.ent_coder != "auto":
            coder = a.ent_coder
        print("coder bake-off on one 4-bit stream: " + json.dumps(sizes) + f" -> {coder}", flush=True)
        cods = build_codecs(coder)
        if a.only:
            cods = {k: v for k, v in cods.items() if k in set(a.only.split(","))}
        cfgs = [tuple(int(x) for x in c.split(":")) for c in a.configs.split(",")]
        target_cfg = (8, 4)
        res = {}
        for it in items:
            name = it["meta"]["id"]
            res[name] = dict(meta=it["meta"], codecs={})
            ref = exact_ref(it)
            for cname, codec in cods.items():
                rows = []
                for b1, b2 in cfgs:
                    r = eval_codec(codec, it, ref, b1, b2)
                    r["cfg"] = [b1, b2]
                    rows.append(r)
                    print(f"{name} {cname} {b1}/{b2} bytes={r['bytes']:9d} err={r['mean']:.5f} "
                          f"worst={r['worst_layer']:.5f} k={r['k_only']:.5f} v={r['v_only']:.5f}", flush=True)
                res[name]["codecs"][cname] = rows
            res[name]["target"] = [r["bytes"] for r in res[name]["codecs"]["cur"] if r["cfg"] == list(target_cfg)][0]
            print(f"{name} target bytes {res[name]['target']}", flush=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"wrote {a.out} in {time.time() - t00:.0f}s", flush=True)
        report(res, cfgs, target_cfg)


def report(res, cfgs, target_cfg):
    names = list(res)
    codecs = list(res[names[0]]["codecs"])
    print("\nbytes (x target) and attention-output relative error, mean/worst layer, per item\n")
    print("codec  cfg  " + "  ".join(f"{n.split('-')[1][:10]:>22s}" for n in names))
    for cname in codecs:
        for b1, b2 in cfgs:
            line = f"{cname:5s} {b1}/{b2} "
            for nm in names:
                r = [x for x in res[nm]["codecs"][cname] if x["cfg"] == [b1, b2]][0]
                line += f"| {r['bytes'] / res[nm]['target']:5.3f}x {r['mean']:.4f}/{r['worst_layer']:.4f} "
            print(line)
    print("\ninterpolated to the current codec's bytes (8/4):\n")
    print("codec  " + "  ".join(f"{n.split('-')[1][:10]:>10s}" for n in names))
    for cname in codecs:
        line = f"{cname:5s} "
        for nm in names:
            pts = [(r["bytes"], r["mean"]) for r in res[nm]["codecs"][cname]]
            e, _ = interp_at(res[nm]["target"], pts)
            line += "|   n/a    " if e is None else f"| {e:.4f}   "
        print(line)


if __name__ == "__main__":
    main()
