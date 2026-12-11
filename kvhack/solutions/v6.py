import math
import os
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
ANCHOR = os.environ.get("KVH_ANCHOR", "0") == "1"  # repeat prompt carries the previous chunk's last ANCHOR_TOKENS
ANCHOR_TOKENS = 8
ROTATE = os.environ.get("KVH_ROTATE", "1") == "1"
CENTER = os.environ.get("KVH_CENTER", "1") == "1"  # subtract the per-head mean K/V before rotation
LLOYD = os.environ.get("KVH_LLOYD", "1") == "1"  # Gaussian Lloyd-Max levels for <= 4 bits

if SCOPE not in ("head", "layer", "global"):
    raise ValueError(f"KVH_SCOPE must be head, layer or global, not {SCOPE!r}")
if SCORE not in ("kvzip", "kvzip+"):
    raise ValueError(f"KVH_SCORE must be kvzip or kvzip+, not {SCORE!r}")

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
ZIP = os.environ.get("KVH_ZIP", "1") == "1"  # Huffman-code the packed symbols with zlib

if POOL % 2 == 0:
    raise ValueError("KVH_POOL must be odd: an even window pools n tokens into n + 1 slots")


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


def zip_bytes(t):
    # Kept as a uint8 tensor: torch.save (pickle protocol 2) stores a bytes object as a latin-1 string, which
    # UTF-8 expands to two bytes for every value above 127.
    c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_HUFFMAN_ONLY)
    return torch.frombuffer(bytearray(c.compress(t.cpu().numpy().tobytes()) + c.flush()), dtype=torch.uint8)


def unzip_bytes(t, device):
    raw = zlib.decompress(t.cpu().numpy().tobytes(), -15)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device)


def encode_codes(q, b):
    if not ZIP:
        return pack_bits(q, b)
    if b in (1, 2, 4, 8):
        return zip_bytes(pack_dense(q, 8 // b))
    # b = 3: sign plane (incompressible) + 2-bit magnitude symbols, 4 per byte
    half = 1 << (b - 1)
    sign = q >= half
    mag = torch.where(sign, q - half, half - 1 - q).to(torch.uint8)
    return (pack_bits(sign.to(torch.uint8), 1), zip_bytes(pack_dense(mag, 8 // (b - 1))))


def decode_codes(p, b, numel, device):
    if not ZIP:
        return unpack_bits(p, b, numel)
    if b in (1, 2, 4, 8):
        return unpack_dense(unzip_bytes(p, device), 8 // b, numel)
    half = 1 << (b - 1)
    sign = unpack_bits(p[0], 1, numel).bool()
    mag = unpack_dense(unzip_bytes(p[1], device), 8 // (b - 1), numel)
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
            # log2 rms in steps of 1/16 octave from 2^-10 to 2^6
            code = ((rms.log2() + 10) * 16).round().clamp(0, 255).to(torch.uint8)
            rms_f = torch.exp2(code.float() / 16 - 10)
            stored = code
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


def dequant_rows(d, b, m, device):
    if m == 0:
        return torch.zeros(0, 128, device=device)
    q = decode_codes(d["q"], b, m * 128, device).view(m, 128)
    if "rms" in d:
        levels, _ = lm_table(b, q.device)
        r = d["rms"]
        r = torch.exp2(r.float() / 16 - 10) if r.dtype == torch.uint8 else r.float()
        return levels[q.long()] * r
    return q.float() * d["sc"].float() + d["lo"].float()


def row_lse(q, k, causal, scale):
    # Per-query log-sum-exp of the attention logits, taken from the fused attention kernel (no score matrix).
    try:
        return torch.ops.aten._scaled_dot_product_flash_attention(q, k, k, 0.0, causal, False, scale=scale)[1].float()
    except (RuntimeError, NotImplementedError):
        mask = None
        if causal:
            mask = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool, device=q.device).tril()[None, None]
        lg = torch.matmul(q, k.transpose(-1, -2)).float() * scale
        if mask is not None:
            lg = lg.masked_fill(~mask, float("-inf"))
        return lg.logsumexp(-1)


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

    def repeat_prompt(self, device):
        text = "\n\nRepeat the previous context exactly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return torch.tensor([self.tok(text, add_special_tokens=False).input_ids], device=device)

    @torch.no_grad()
    def value_out_norm(self, layer, v, chunk=512):
        # ||W_O v_i||: norm, over the whole residual width, of what this (kv head, GQA group) writes through
        # o_proj for value i. o_proj.weight is [residual, kv_heads * groups * 128]; the group is the query head.
        w = layer.self_attn.o_proj.weight
        H, d = v.shape[0], v.shape[2]
        g = w.shape[1] // (H * d)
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
        body = ids[:, 3:] if int(ids[0, 0]) == im_start else ids  # drop "<|im_start|>user\n"
        head = self.repeat_prompt(dev)
        L, H = len(kv), kv[0][0].shape[1]
        S = torch.zeros(L, H, n, device=dev)
        scale = 1.0 / math.sqrt(128)
        wov = {} if SCORE == "kvzip+" else None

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
            kcx = kc.repeat_interleave(g, 0)[None]  # [1, 32, n, 128]
            kx = k.repeat_interleave(g, 0)[None]
            # log-sum-exp of every reconstruction query over cache keys and over the causal chunk keys
            lse = torch.logaddexp(row_lse(q[None], kcx, False, scale), row_lse(q[None], kx, True, scale))[0]  # [32, m]
            qs = q * scale
            if wov is not None:
                if li not in wov:
                    wov[li] = self.value_out_norm(self.model.model.layers[li], kv[li][1][0])
                hlog = h[0].float().norm(dim=-1).log()  # [m], the layer input hidden norm
            best = None
            for a in range(0, m, QSUB):
                lg = torch.baddbmm(-lse[:, a:a + QSUB, None].to(qs.dtype), qs[:, a:a + QSUB], kcx[0].transpose(1, 2))
                if wov is not None:
                    # dividing a probability by ||h_j|| is subtracting its log, so the query max stays exact
                    lg = lg - hlog[a:a + QSUB].to(lg.dtype)[None, :, None]
                cur = lg.reshape(H, g, -1, n).amax(2)  # max over the queries of each (kv head, group)
                best = cur if best is None else torch.maximum(best, cur)
            best = best.float().exp()
            if wov is not None:
                best = best * wov[li]
            S[li] = torch.maximum(S[li], best.amax(1))

        hooks = [layer.self_attn.register_forward_pre_hook(score, with_kwargs=True) for layer in self.model.model.layers]
        try:
            for a in range(0, body.shape[1], CHUNK):
                hd = head
                if ANCHOR and a > 0:
                    # Same position as KVPress: the prompt text, the previous chunk's last tokens, then the suffix.
                    hd = torch.cat([head, body[:, max(0, a - ANCHOR_TOKENS):a]], 1)
                x = torch.cat([hd, body[:, a:a + CHUNK]], 1)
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
            tiers = [dict(mk=mk.half(), mv=mv.half())]
            for j, (_, b) in enumerate(TIERS):
                sel = (rank >= edges[j]) & (rank < edges[j + 1])
                cnt = sel.sum(1).to(torch.int32)
                hh, tt = sel.nonzero(as_tuple=True)
                tiers.append(dict(cnt=cnt, k=quant_rows(k[hh, tt], b[0]), v=quant_rows(v[hh, tt], b[1])))
            layers.append(tiers)
        return dict(layers=layers)

    @torch.no_grad()
    def decompress(self, c):
        out = []
        for tiers in c["layers"]:
            means, tiers = tiers[0], tiers[1:]
            ks, vs, cnts = [], [], []
            for (_, b), d in zip(TIERS, tiers):
                m = int(d["cnt"].sum())
                cnts.append(d["cnt"].long())
                ks.append(dequant_rows(d["k"], b[0], m, d["cnt"].device))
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
