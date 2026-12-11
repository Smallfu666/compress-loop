import lzma
import math
import os
import sys
import zlib

import torch
import torch.nn.functional as F
from transformers import DynamicCache

# TIERS: "frac:bits,frac:bits,..." from most to least important; tokens past the last tier are evicted.
# Fractions are of all (head, token) slots of a scope; the window and sink tokens always go to the first tier.
# A tier is "frac:bits" or "frac:kbits/vbits".
TIERS = [(float(f), tuple(int(x) for x in (b.split("/") * 2)[:2]))
         for f, b in (t.split(":") for t in os.environ.get("KVH_TIERS", "0.05:8,0.15:4").split(","))]
SCOPE = os.environ.get("KVH_SCOPE", "layer")  # head: same count per head; layer: heads share a layer budget; global: one budget
SCORE = os.environ.get("KVH_SCORE", "kvzip")  # kvzip: a_ji; kvzip+: a_ji * ||W_O v_i|| / ||h_j||
DENOM = os.environ.get("KVH_DENOM", "full")  # full: every chunk scores against all cache keys; local: KVPress's subset
PREC = os.environ.get("KVH_PREC", "f32")  # f32: float32 numerator, log h and W_O v (LSE: see row_lse); bf16: v5
ENT = os.environ.get("KVH_ENT", "huff")  # huff: zlib Huffman-only (v5); lzma: keep the smaller of it and raw LZMA2
ANCHOR = os.environ.get("KVH_ANCHOR", "0") == "1"  # repeat prompt carries the previous chunk's last ANCHOR_TOKENS
ANCHOR_TOKENS = 8
ROTATE = os.environ.get("KVH_ROTATE", "1") == "1"
CENTER = os.environ.get("KVH_CENTER", "1") == "1"  # subtract the per-head mean K/V before rotation
LLOYD = os.environ.get("KVH_LLOYD", "1") == "1"  # Gaussian Lloyd-Max levels for <= 4 bits
STATS = os.environ.get("KVH_STATS", "0") == "1"  # print the resolved configuration and the memory peak
CHANNEL = os.environ.get("KVH_CHANNEL", "off")  # off | rms | rms-shuffle: per-layer/head K4:K2 = 16:112


def choice(name, value, allowed):
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)}, not {value!r}")
    return value


choice("KVH_SCOPE", SCOPE, ("head", "layer", "global"))
choice("KVH_SCORE", SCORE, ("kvzip", "kvzip+"))
choice("KVH_DENOM", DENOM, ("full", "local"))
choice("KVH_PREC", PREC, ("f32", "bf16"))
choice("KVH_ENT", ENT, ("huff", "lzma"))
choice("KVH_CHANNEL", CHANNEL, ("off", "rms", "rms-shuffle"))
if CHANNEL != "off" and (len(TIERS) != 1 or TIERS[0][1] != (3, 2)):
    raise ValueError("KVH_CHANNEL requires exactly one K3/V2 tier")

# Lloyd-Max reconstruction levels for N(0, 1), positive half; the code is symmetric.
LM_LEVELS = {
    1: [0.7979],
    2: [0.4528, 1.5104],
    3: [0.2451, 0.7560, 1.3440, 2.1520],
    4: [0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326],
}
SINK = 4
POOL = int(os.environ.get("KVH_POOL", "1"))
CHUNK = int(os.environ.get("KVH_CHUNK", "2048"))  # context tokens replayed per reconstruction pass
QSUB = int(os.environ.get("KVH_QSUB", "1024"))  # reconstruction queries scored at once
TAIL = int(os.environ.get("KVH_TAIL", "16"))  # last context tokens always kept
RMS8 = os.environ.get("KVH_RMS8", "0") == "1"  # store the row RMS as an 8-bit log2 code instead of fp16
ZIP = os.environ.get("KVH_ZIP", "1") == "1"  # entropy-code the packed symbols
if CHANNEL != "off" and (ENT != "huff" or RMS8):
    raise ValueError("channel comparisons keep ENT=huff and RMS8 disabled")

if POOL % 2 == 0:
    raise ValueError("KVH_POOL must be odd: an even window pools n tokens into n + 1 slots")
if CHUNK <= 0:
    raise ValueError("KVH_CHUNK must be positive")

# KVPress splits the repeat prompt into an instruction, the previous chunk's tail and the chat suffix, and
# tokenizes the three separately. Chunk 1 keeps v5's single string, which is the same instruction plus suffix.
REPEAT = '\n\nRepeat the previous context exactly.'
REPEAT_FROM = '\n\nRepeat the part of the previous context exactly, starting with'
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'

# Raw LZMA2 with fixed filters: the decoder needs no header beyond the tag that says the stream is LZMA2.
LZ_FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 9}]
SEEN = {"flash": 0, "fallback": 0, "banner": False, "rms8": 0}


def hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def pack_bits(q, b):
    # q: uint8 values < 2**b -> uint8 [b, ceil(numel/8)] bit planes
    q = q.reshape(-1)
    pad = (-q.numel()) % 8
    if pad:
        q = torch.cat([q, q.new_zeros(pad)])
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=q.device)
    return torch.stack([(((q >> j) & 1).view(-1, 8) * w).sum(1, dtype=torch.uint8) for j in range(b)])


def unpack_bits(p, b, numel):
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=p.device)
    q = torch.zeros(p.shape[1] * 8, dtype=torch.uint8, device=p.device)
    for j in range(b):
        q |= (((p[j][:, None] & w) > 0).to(torch.uint8) << j).view(-1)
    return q[:numel]


def lm_table(b, device):
    pos = torch.tensor(LM_LEVELS[b], device=device)
    levels = torch.cat([-pos.flip(0), pos])
    return levels, (levels[1:] + levels[:-1]) / 2


def pack_dense(q, per):
    # Put `per` symbols of 8/per bits into each byte (per in 1, 2, 4, 8).
    w = 8 // per
    q = q.reshape(-1)
    pad = (-q.numel()) % per
    if pad:
        q = torch.cat([q, q.new_zeros(pad)])
    q = q.view(-1, per).to(torch.int32)
    shifts = torch.arange(per, device=q.device, dtype=torch.int32) * w
    return (q << shifts).sum(1).to(torch.uint8)


def unpack_dense(p, per, numel):
    w = 8 // per
    shifts = torch.arange(per, device=p.device, dtype=torch.int32) * w
    return ((p.to(torch.int32)[:, None] >> shifts) & ((1 << w) - 1)).reshape(-1)[:numel].to(torch.uint8)


def as_tensor(raw):
    # Kept as a uint8 tensor: torch.save (pickle protocol 2) stores a bytes object as a latin-1 string, which
    # UTF-8 expands to two bytes for every value above 127.
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8)


def huff(raw):
    c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_HUFFMAN_ONLY)
    return c.compress(raw) + c.flush()


def lzma2(raw):
    return lzma.compress(raw, format=lzma.FORMAT_RAW, filters=LZ_FILTERS)


def encode_stream(t):
    # A compressed stream is a plain uint8 tensor for Huffman and {"lz": tensor} for LZMA2, so decompress()
    # reads the coder out of the artifact instead of the environment. ENT=huff keeps v5's bytes exactly.
    if ENT == "huff":
        return as_tensor(huff(t.cpu().numpy().tobytes()))
    raw = t.cpu().numpy().tobytes()
    best = as_tensor(huff(raw))
    packed = lzma2(raw)
    if len(packed) < best.numel():
        return {"lz": as_tensor(packed)}
    return best


def encode_plane(t):
    # The 3-bit sign plane is incompressible under Huffman, so it is stored raw; LZMA2 sometimes still wins.
    if ENT == "huff":
        return t
    raw = t.cpu().numpy().tobytes()
    packed = lzma2(raw)
    return {"lz": as_tensor(packed)} if len(packed) < len(raw) else t


def stream_symbols(p, device):
    if isinstance(p, dict):
        raw = lzma.decompress(p["lz"].cpu().numpy().tobytes(), format=lzma.FORMAT_RAW, filters=LZ_FILTERS)
        return as_tensor(raw).to(device)
    return as_tensor(zlib.decompress(p.cpu().numpy().tobytes(), -15)).to(device)


def encode_codes(q, b):
    if not ZIP:
        return pack_bits(q, b)
    if b in (1, 2, 4, 8):
        return encode_stream(pack_dense(q, 8 // b))
    # b = 3: sign plane + 2-bit magnitude symbols, 4 per byte
    half = 1 << (b - 1)
    sign = q >= half
    mag = torch.where(sign, q - half, half - 1 - q).to(torch.uint8)
    return (encode_plane(pack_bits(sign.to(torch.uint8), 1)), encode_stream(pack_dense(mag, 8 // (b - 1))))


def decode_codes(p, b, numel, device):
    if not ZIP:
        return unpack_bits(p, b, numel)
    if b in (1, 2, 4, 8):
        return unpack_dense(stream_symbols(p, device), 8 // b, numel)
    half = 1 << (b - 1)
    # the sign plane is stored raw (a bit tensor) or LZMA2-compressed, never Huffman-coded
    plane = stream_symbols(p[0], device) if isinstance(p[0], dict) else p[0].to(device)
    sign = unpack_bits(plane, 1, numel).bool()
    mag = unpack_dense(stream_symbols(p[1], device), 8 // (b - 1), numel)
    return torch.where(sign, mag + half, half - 1 - mag).to(torch.uint8)


def quant_rows(x, b):
    # Per-row quantization of x [m, 128] float32: Lloyd-Max levels scaled by the row RMS, or uniform min/max.
    if x.shape[0] == 0:
        # A tier can be empty (small fraction, or forced sinks/tail already fill the first one). Mean over no
        # rows is NaN, so return empty tensors instead of a NaN scale in the artifact.
        empty = torch.zeros(0, dtype=torch.uint8, device=x.device)
        if LLOYD and b in LM_LEVELS:
            return dict(q=empty, rms=torch.zeros(0, 1, dtype=torch.half, device=x.device))
        return dict(q=empty, lo=torch.zeros(0, 1, dtype=torch.half, device=x.device),
                    sc=torch.zeros(0, 1, dtype=torch.half, device=x.device))
    if LLOYD and b in LM_LEVELS:
        rms = x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6)
        if RMS8:
            # 1/16 octave steps from 2^-10 to 2^(255/16-10) = 2^5.9375. A row outside that range would be
            # clamped and its scale silently wrong, so the whole tensor keeps the fp16 scale instead and the
            # fallback is counted; the decoder tells the two apart by the stored dtype.
            code = ((rms.log2() + 10) * 16).round()
            if float(code.min()) < 0 or float(code.max()) > 255:
                SEEN["rms8"] += 1
                stored = rms.half()
                rms_f = stored.float()
            else:
                stored = code.to(torch.uint8)
                rms_f = torch.exp2(stored.float() / 16 - 10)
        else:
            stored = rms.half()
            rms_f = stored.float()
        levels, cuts = lm_table(b, x.device)
        q = torch.bucketize(x / rms_f, cuts).to(torch.uint8)
        return dict(q=encode_codes(q, b), rms=stored)
    lo = x.amin(1, keepdim=True)
    scale = (x.amax(1, keepdim=True) - lo).clamp_min(1e-6) / (2 ** b - 1)
    q = ((x - lo) / scale).round().clamp(0, 2 ** b - 1).to(torch.uint8)
    return dict(q=encode_codes(q, b), lo=lo.half(), sc=scale.half())


def dequant_rows(d, b, m, device, width=128):
    if m == 0:
        return torch.zeros(0, width, device=device)
    q = decode_codes(d["q"], b, m * width, device).view(m, width)
    if "rms" in d:
        levels, _ = lm_table(b, q.device)
        r = d["rms"]
        r = torch.exp2(r.float() / 16 - 10) if r.dtype == torch.uint8 else r.float()
        return levels[q.long()] * r
    return q.float() * d["sc"].float() + d["lo"].float()


def channel_order(x, mode):
    # Compute importance in the original K channel coordinates, before mean removal or Hadamard rotation.
    if mode == "rms":
        return x.pow(2).mean(1).argsort(dim=-1, descending=True)
    # Deterministic permutation for the same 16:112 profile without content-dependent channel ordering.
    return (torch.arange(128, device=x.device) * 37 % 128)[None].expand(x.shape[0], -1)


def channel_quant_rows(x, order, heads):
    if x.shape[0] == 0:
        return dict(order=torch.zeros(0, 128, dtype=torch.int16, device=x.device),
                    groups={str(b): quant_rows(x, b) for b in (4, 2)})
    out = {"groups": {}}
    for b, part in ((4, slice(0, 16)), (2, slice(16, 128))):
        cols = order[heads.clone(), part]
        out["groups"][str(b)] = quant_rows(x.gather(1, cols), b)
    return out


def dequant_selected(d, b, m, counts, device):
    if "groups" not in d:
        return dequant_rows(d, b, m, device)
    order = d["order"].to(device).long()
    if counts.numel() != order.shape[0] or int(counts.sum()) != m:
        raise ValueError("channel counts do not match order and selected row count")
    expected = torch.arange(128, device=device).repeat_interleave(order.shape[0])
    if not torch.equal(order.flatten().sort().values, expected):
        raise ValueError("channel order must be a permutation of 0..127 for every head")
    heads = torch.repeat_interleave(torch.arange(order.shape[0], device=device), counts)
    if heads.numel() > 1 and not bool((heads[1:] >= heads[:-1]).all()):
        raise ValueError("channel rows must be head-sorted")
    out = torch.zeros(m, 128, device=device)
    for bits, part in ((4, slice(0, 16)), (2, slice(16, 128))):
        cols = order[heads.clone(), part]
        width = cols.shape[1]
        out.scatter_(1, cols, dequant_rows(d["groups"][str(bits)], bits, m, device, width))
    return out


def row_lse(q, k, causal, scale, chunk=128):
    # Per-query log-sum-exp of the attention logits, from the fused attention kernel when it is available: it
    # takes q/k in their own dtype (bf16 on the GPU, because the model and the cache are bf16) and returns an
    # fp32 LSE. The fallback is chunked so a 16k dense pass stays bounded, and it keeps that same dtype for the
    # matmul when PREC=bf16 (v5's arithmetic), while PREC=f32 does the matmul in float32.
    try:
        out = torch.ops.aten._scaled_dot_product_flash_attention(q, k, k, 0.0, causal, False, scale=scale)[1].float()
        SEEN["flash"] += 1
        return out
    except (RuntimeError, NotImplementedError):
        SEEN["fallback"] += 1
        if PREC == "f32":
            q, k = q.float(), k.float()
        rows = max(1, min(chunk, (1 << 24) // (q.shape[1] * k.shape[2])))
        outs = []
        for a in range(0, q.shape[2], rows):
            lg = torch.matmul(q[:, :, a:a + rows], k.transpose(-1, -2)).float() * scale
            if causal:
                idx = torch.arange(a, a + lg.shape[2], device=q.device)
                lg = lg.masked_fill(torch.arange(k.shape[2], device=q.device)[None, :] > idx[:, None], float("-inf"))
            outs.append(lg.logsumexp(-1))
        return torch.cat(outs, 2)


def tier_edges(unit, n):
    # Rank edges of the tiers over `unit` slots; the first edge also has to cover the forced sink and tail slots.
    forced = (SINK + TAIL) * unit // n
    edges, acc = [0], 0.0
    for f, _ in TIERS:
        acc += f
        edges.append(min(unit, max(forced if len(edges) == 1 else edges[-1], round(acc * unit))))
    return edges


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        self.H = hadamard(128)
        self.model = model
        self.tok = tokenizer

    def ids(self, text, device):
        return torch.tensor([self.tok(text, add_special_tokens=False).input_ids], device=device)

    def repeat_prompt(self, device):
        # Chunk 1 of both modes: v5's single string, which is KVPress's first instruction plus the chat suffix.
        return self.ids(REPEAT + SUFFIX, device)

    def anchor_prompt(self, device, prev):
        # KVPress order: instruction, previous chunk's last tokens, suffix. Tokenized separately, as KVPress does.
        return torch.cat([self.ids(REPEAT_FROM, device), prev, self.ids(SUFFIX, device)], 1)

    @torch.no_grad()
    def value_out_norm(self, layer, v, chunk=512):
        # ||W_O v_i||: norm, over the whole residual width, of what this (kv head, GQA group) writes through
        # o_proj for value i. o_proj.weight is [residual, kv_heads * groups * 128]; the group is the query head.
        w = layer.self_attn.o_proj.weight
        H, d = v.shape[0], v.shape[2]
        g = w.shape[1] // (H * d)
        if PREC == "f32":
            w, v = w.float(), v.float()
        w = w.view(w.shape[0], H, g, d)
        out = torch.empty(H, g, v.shape[1], dtype=torch.float32, device=v.device)
        for a in range(0, v.shape[1], chunk):
            out[:, :, a:a + chunk] = torch.einsum("j h g i, h t i -> h g t j", w, v[:, a:a + chunk]).float().norm(dim=-1)
        return out

    @torch.no_grad()
    def recon_scores(self, kv, info):
        # Importance of every context KV = the largest attention it gets from any query while the model
        # re-reads the context after a "repeat the previous context" instruction (teacher forced, in chunks).
        n = kv[0][0].shape[2]
        dev = kv[0][0].device
        ids = info["input_ids"].to(dev)
        im_start = self.tok.convert_tokens_to_ids("<|im_start|>")
        # KVPress starts at prefix_length: the replay text drops the chat prefix but the cache does not, so
        # every cache index below is the replay index plus `prefix`.
        prefix = 3 if int(ids[0, 0]) == im_start else 0
        body = ids[:, prefix:]
        head = self.repeat_prompt(dev)
        L, H = len(kv), kv[0][0].shape[1]
        S = torch.zeros(L, H, n, device=dev)
        scale = 1.0 / math.sqrt(128)
        wov = {} if SCORE == "kvzip+" else None
        seg = {"lo": 0, "hi": 0}

        def score(mod, args, kwargs):
            li = mod.layer_idx
            h = kwargs["hidden_states"]
            cos, sin = kwargs["position_embeddings"]
            m = h.shape[1]
            cos, sin = cos[:, None], sin[:, None]
            q = mod.q_norm(mod.q_proj(h).view(1, m, -1, 128)).transpose(1, 2)
            k = mod.k_norm(mod.k_proj(h).view(1, m, -1, 128)).transpose(1, 2)
            q = (q * cos + torch.cat([-q[..., 64:], q[..., :64]], -1) * sin)[0]
            k = (k * cos + torch.cat([-k[..., 64:], k[..., :64]], -1) * sin)[0]
            kc = kv[li][0][0]
            g = q.shape[0] // H
            kcx = kc.repeat_interleave(g, 0)[None]  # [1, q_heads, n, 128]
            kx = k.repeat_interleave(g, 0)[None]
            lo, hi = prefix + seg["lo"], prefix + seg["hi"]
            sink = min(SINK, lo)
            if DENOM == "local":
                # KVPress L304: the denominator sees the sinks, this chunk and the repeat tokens only.
                cols = torch.cat([kcx[..., :sink, :], kcx[..., lo:hi, :]], 2)
            else:
                cols = kcx
            keys = cols.shape[2]
            # log-sum-exp of every reconstruction query over cache keys and over the causal chunk keys
            lse = torch.logaddexp(row_lse(q[None], cols, False, scale), row_lse(q[None], kx, True, scale))[0]
            qd = q.float() if PREC == "f32" else q
            kd = cols[0].float() if PREC == "f32" else cols[0]
            qs = qd * scale
            if wov is not None:
                if li not in wov:
                    wov[li] = self.value_out_norm(self.model.model.layers[li], kv[li][1][0])
                hlog = h[0].float().norm(dim=-1).log()  # [m], the layer input hidden norm
                wv = wov[li]
                if DENOM == "local":
                    wv = torch.cat([wv[:, :, :sink], wv[:, :, lo:hi]], 2)
            rows = QSUB if PREC != "f32" else max(1, min(QSUB, (1 << 27) // (q.shape[0] * keys)))
            best = None
            for a in range(0, m, rows):
                lg = torch.baddbmm(-lse[:, a:a + rows, None].to(qs.dtype), qs[:, a:a + rows], kd.transpose(1, 2))
                if wov is not None:
                    # dividing a probability by ||h_j|| is subtracting its log, so the query max stays exact
                    lg = lg - hlog[a:a + rows].to(lg.dtype)[None, :, None]
                cur = lg.reshape(H, g, -1, keys).amax(2)  # max over the queries of each (kv head, group)
                best = cur if best is None else torch.maximum(best, cur)
            best = best.float().exp()
            if wov is not None:
                best = best * wv
            if DENOM == "local":
                # only this chunk's columns carry a score; the first chunk covers the sinks in its own range
                S[li, :, lo:hi] = torch.maximum(S[li, :, lo:hi], best[:, :, sink:].amax(1))
            else:
                S[li] = torch.maximum(S[li], best.amax(1))

        hooks = [layer.self_attn.register_forward_pre_hook(score, with_kwargs=True) for layer in self.model.model.layers]
        try:
            for a in range(0, body.shape[1], CHUNK):
                hd = head
                if ANCHOR and a > 0:
                    hd = self.anchor_prompt(dev, body[:, max(0, a - ANCHOR_TOKENS):a])
                x = torch.cat([hd, body[:, a:a + CHUNK]], 1)
                seg["lo"], seg["hi"] = a, a + x.shape[1] - hd.shape[1]  # body coordinates, prefix added later
                cache = DynamicCache()
                for i, (k, v) in enumerate(kv):
                    cache.update(k, v, i)
                pos = torch.arange(n, n + x.shape[1], device=dev)[None]
                self.model.model(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True)
                del cache
        finally:
            for h in hooks:
                h.remove()
        return S

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n = kv[0][0].shape[2]
        Hn = kv[0][0].shape[1]
        if STATS and not SEEN["banner"]:
            SEEN["banner"] = True
            print(config(), file=sys.stderr, flush=True)
        S = self.recon_scores(kv, info)  # [layers, heads, n]
        if POOL > 1:
            S = F.max_pool1d(S, POOL, 1, POOL // 2)
        S[:, :, :SINK] = float("inf")
        S[:, :, n - TAIL:] = float("inf")
        # Rank every slot inside its scope (one head, one layer, or the whole model); tier j holds ranks in
        # [edge[j], edge[j+1]). Sinks and the tail are inf, so every head keeps them in the first tier.
        unit = {"head": n, "layer": Hn * n, "global": S.numel()}[SCOPE]
        flat = S.reshape(-1, unit)
        order = flat.argsort(1, descending=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(unit, device=S.device).expand_as(order))
        ranks = ranks.view_as(S)
        edges = tier_edges(unit, n)
        del S, flat, order
        Hm = self.H.to(ranks.device)
        layers = []
        for (k, v), rank in zip(kv, ranks):
            k, v = k[0].float(), v[0].float()
            mk = k.mean(1, keepdim=True) if CENTER else torch.zeros_like(k[:, :1])
            mv = v.mean(1, keepdim=True) if CENTER else torch.zeros_like(v[:, :1])
            k = k - mk
            v = v - mv
            if ROTATE:
                k = k @ Hm
                v = v @ Hm
            order = channel_order(k, CHANNEL) if CHANNEL != "off" else None
            tiers = [dict(mk=mk.half(), mv=mv.half())]
            for j, (_, b) in enumerate(TIERS):
                sel = (rank >= edges[j]) & (rank < edges[j + 1])
                cnt = sel.sum(1).to(torch.int32)
                hh, tt = sel.nonzero(as_tuple=True)
                if CHANNEL != "off":
                    kd = channel_quant_rows(k[hh, tt], order, hh)
                    kd["order"] = order.to(torch.int16)
                else:
                    kd = quant_rows(k[hh, tt], b[0])
                tiers.append(dict(cnt=cnt, k=kd, v=quant_rows(v[hh, tt], b[1])))
            layers.append(tiers)
        if STATS and SCOPE == "global":
            # per-layer kept slots straight from the artifact's per-tier counts, no format change
            kept = ",".join(str(int(sum(int(t["cnt"].sum()) for t in tiers[1:]))) for tiers in layers)
            print(f"v6 kept {kept}", file=sys.stderr, flush=True)
        if STATS and SEEN["rms8"]:
            print(f"v6 rms8 fp16 fallback {SEEN['rms8']} tensors", file=sys.stderr, flush=True)
        if STATS and torch.cuda.is_available():
            print(f"v6 mem alloc={torch.cuda.max_memory_allocated() / 2**30:.2f} "
                  f"reserved={torch.cuda.max_memory_reserved() / 2**30:.2f} "
                  f"flash={SEEN['flash']} fallback={SEEN['fallback']}", file=sys.stderr, flush=True)
        obj = dict(layers=layers)
        if CHANNEL != "off":
            obj["channel_profile"] = dict(mode=CHANNEL, split=[16, 112], tiers=TIERS)
        return obj

    @torch.no_grad()
    def decompress(self, c):
        if CHANNEL != "off" or "channel_profile" in c:
            profile = c.get("channel_profile")
            if profile is None:
                raise ValueError("missing channel_profile in active artifact")
            if (profile["mode"] != CHANNEL or profile["split"] != [16, 112]
                    or profile["tiers"] != TIERS):
                raise ValueError("channel_profile mismatch in artifact")
        out = []
        for tiers in c["layers"]:
            means, tiers = tiers[0], tiers[1:]
            ks, vs, cnts = [], [], []
            for (_, b), d in zip(TIERS, tiers):
                m = int(d["cnt"].sum())
                cnts.append(d["cnt"].long())
                ks.append(dequant_selected(d["k"], b[0], m, d["cnt"].long(), d["cnt"].device))
                vs.append(dequant_rows(d["v"], b[1], m, d["cnt"].device))
            cnt = torch.stack(cnts)  # [tiers, heads]
            Hn = cnt.shape[1]
            per_head = cnt.sum(0)
            L = int(per_head.max())
            K = torch.zeros(Hn, L, 128, device=cnt.device)
            V = torch.zeros(Hn, L, 128, device=cnt.device)
            fill = torch.zeros(Hn, dtype=torch.long, device=cnt.device)
            for j in range(len(TIERS)):
                c_j = cnt[j]
                head = torch.repeat_interleave(torch.arange(Hn, device=cnt.device), c_j)
                start = torch.cumsum(c_j, 0) - c_j
                slot = fill[head] + torch.arange(head.numel(), device=cnt.device) - start[head]
                K[head, slot] = ks[j]
                V[head, slot] = vs[j]
                fill += c_j
            if ROTATE:
                Hm = self.H.to(K.device)
                K = K @ Hm.T
                V = V @ Hm.T
            K = K + means["mk"].float()
            V = V + means["mv"].float()
            mask = torch.arange(L, device=cnt.device)[None, :] < per_head[:, None]
            out.append((K[None].bfloat16(), V[None].bfloat16(), mask[None]))
        return out


def config():
    tiers = ",".join(f"{f:g}:{b[0]}/{b[1]}" for f, b in TIERS)
    return (f"v6 config scope={SCOPE} score={SCORE} denom={DENOM} prec={PREC} ent={ENT} anchor={int(ANCHOR)} "
            f"channel={CHANNEL} tiers={tiers} pool={POOL} chunk={CHUNK} qsub={QSUB} sink={SINK} tail={TAIL} zip={int(ZIP)} "
            f"rms8={int(RMS8)} rotate={int(ROTATE)} center={int(CENTER)} lloyd={int(LLOYD)}")
