import math
import os
import zlib

import torch
import torch.nn.functional as F

# v8 is v7 with one change: the importance of a (head, token) slot comes from NVIDIA's KVzap-Linear surrogate
# instead of our own reconstruction replay. Everything downstream (tier edges, Lloyd-Max quantisation, the
# artifact layout, the full-length output with a mask) is v7's, so a given score tensor produces v7's bytes.
# TIERS: "frac:bits,frac:bits,..." from most to least important; tokens past the last tier are evicted.
# Fractions are of all (head, token) slots of the scope (the whole model by default); the window and sink tokens
# always go to the first tier.
# A tier is "frac:bits" or "frac:kbits/vbits".
TIERS = [(float(f), tuple(int(x) for x in (b.split("/") * 2)[:2]))
         for f, b in (t.split(":") for t in '0.04:4/4,0.16:3/2'.split(","))]
# global: one budget for the whole model, which was the best dev result so far (heads and layers compete, so the
# forced sinks and tail are what keeps every (layer, head) alive); layer and head keep the budget local instead.
SCOPE = 'global'
ROTATE = '1' == "1"
CENTER = '1' == "1"  # subtract the per-head mean K/V before rotation
LLOYD = '1' == "1"  # Gaussian Lloyd-Max levels for <= 4 bits
SELECT = 'tiers'  # tiers: keep a fixed fraction; threshold: KVzap's own rule
THR = float('-4')  # KVzap predicts a log score; upstream's example threshold is -4
SW = int('128')  # upstream DMS protects the most recent 128 tokens from eviction
ASSETS = ''  # empty: assets.pt next to this file, which is where the judge unpacks it

# Lloyd-Max reconstruction levels for N(0, 1), positive half; the code is symmetric.
LM_LEVELS = {
    1: [0.7979],
    2: [0.4528, 1.5104],
    3: [0.2451, 0.7560, 1.3440, 2.1520],
    4: [0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326],
}
SINK = 4
POOL = int('1')
TAIL = int('128')  # last context tokens always kept
FLOOR = float('0.05')  # share of each layer's slots kept before the global ranking
RMS8 = '0' == "1"  # store the row RMS as an 8-bit log2 code instead of fp16
ZIP = '1' == "1"  # Huffman-code the packed symbols with zlib

if SELECT not in ("tiers", "threshold"):
    raise ValueError(f"KVH_SELECT must be tiers or threshold, not {SELECT!r}")
if SCOPE not in ("head", "layer", "global"):
    raise ValueError(f"KVH_SCOPE must be one of head, layer, global, not {SCOPE!r}")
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
        # A tier can hold no slot at all (threshold mode, or a fraction smaller than the forced sinks); an empty
        # stream decodes to zero bytes, which torch.frombuffer rejects, so return the empty rows directly.
        return torch.zeros(0, 128, device=device)
    q = decode_codes(d["q"], b, m * 128, device).view(m, 128)
    if "rms" in d:
        levels, _ = lm_table(b, q.device)
        r = d["rms"]
        r = torch.exp2(r.float() / 16 - 10) if r.dtype == torch.uint8 else r.float()
        return levels[q.long()] * r
    return q.float() * d["sc"].float() + d["lo"].float()


def tier_edges(unit, n):
    # Rank edges of the tiers over `unit` slots; the first edge also has to cover the forced sink and tail slots.
    forced = (SINK + TAIL) * unit // n
    edges, acc = [0], 0.0
    for f, _ in TIERS:
        acc += f
        edges.append(min(unit, max(forced if len(edges) == 1 else edges[-1], round(acc * unit))))
    return edges


def asset_path():
    return ASSETS or os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")


def load_assets(path):
    # The scorer's weights are fixed parameters, so they live in assets.pt (built by tools/make_kvzap_assets.py)
    # rather than being recomputed: __init__ has to be deterministic in both judge processes.
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"v8 scores with KVzap-Linear, so it needs the weights at {path}; run kvhack/tools/make_kvzap_assets.py "
            "to write them from the pinned nvidia/KVzap-linear-Qwen3-8B revision, or set KVH_ASSETS to that file")
    a = torch.load(path, map_location="cpu", weights_only=True)
    w, b = a["w"].float().contiguous(), a["b"].float().contiguous()
    if w.dim() != 3 or b.shape != w.shape[:2]:
        raise ValueError(f"{path}: expected w [layers, kv_heads, hidden] and b [layers, kv_heads], "
                         f"got {tuple(w.shape)} and {tuple(b.shape)}")
    return w, b


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        self.H = hadamard(128)
        self.w, self.b = load_assets(asset_path())
        self.seen = {}  # layer -> scores [kv_heads, n] of the last prefill, dropped by compress()

    @torch.no_grad()
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        # KVzap's linear head reads one token's hidden state alone, so the score can be taken here instead of
        # keeping 36 layers of hidden states (4.8 GB at 16k) alive until compress().
        h = hidden_states
        if not 0 <= layer_idx < self.w.shape[0]:
            raise ValueError(f"assets.pt holds {self.w.shape[0]} layers, so it cannot score layer {layer_idx}")
        if h.shape[-1] != self.w.shape[2]:
            raise ValueError(f"assets.pt scores hidden size {self.w.shape[2]}, this model's is {h.shape[-1]}")
        # Upstream casts the linear to the hidden dtype (kvzap_press.py:81), so the score of the judge is a bf16
        # matmul result; running it any other way would rank different slots. Widening to float32 afterwards only
        # keeps the stored scores exact, it does not change their order.
        w = self.w[layer_idx].to(device=h.device, dtype=h.dtype)
        b = self.b[layer_idx].to(device=h.device, dtype=h.dtype)
        out = torch.empty(h.shape[1], w.shape[0], dtype=torch.float32, device=h.device)
        for a in range(0, h.shape[1], 4096):
            out[a:a + 4096] = F.linear(h[0, a:a + 4096], w, b).float()
        self.seen[int(layer_idx)] = out.T.contiguous()

    def zap_scores(self, kv):
        n, Hn = kv[0][0].shape[2], kv[0][0].shape[1]
        if not self.seen:
            raise RuntimeError("v8 takes its scores from observe_prefill; the judge calls it during prefill and "
                               "compress() clears it, so compress() without a fresh prefill has nothing to score")
        S = torch.empty(len(kv), Hn, n, device=kv[0][0].device)
        for li in range(len(kv)):
            s = self.seen.get(li)
            if s is None:
                raise RuntimeError(f"observe_prefill never saw layer {li}, which compress() has to score")
            if tuple(s.shape) != (Hn, n):
                raise RuntimeError(f"layer {li}: observe_prefill scored {tuple(s.shape)} slots but the cache has "
                                   f"{(Hn, n)} (kv_heads, tokens); a second prefill of a different length?")
            S[li] = s
        return S

    def selection(self, S, n):
        # Per-tier keep masks [layers, kv_heads, n], one per entry of TIERS.
        if SELECT == "threshold":
            # Upstream DMSPress evicts every slot whose score is below the threshold, except the last
            # sliding_window_size tokens, and protects nothing else (dms_press.py:99-106); there is no upstream rule
            # for splitting bits among the kept slots, so all of them use tier 0's widths and later tiers stay empty.
            keep = S >= THR
            keep[:, :, max(0, n - SW):] = True
            return [keep] + [torch.zeros_like(keep) for _ in range(len(TIERS) - 1)]
        unit = {"head": S.shape[2], "layer": S.shape[1] * S.shape[2], "global": S.numel()}[SCOPE]
        flat = S.reshape(-1, unit)
        order = flat.argsort(1, descending=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(unit, device=S.device).expand_as(order))
        ranks = ranks.view_as(S)
        edges = tier_edges(unit, n)
        return [(ranks >= edges[j]) & (ranks < edges[j + 1]) for j in range(len(TIERS))]

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n = kv[0][0].shape[2]
        try:
            S = self.zap_scores(kv)  # [layers, heads, n]
            if POOL > 1:
                S = F.max_pool1d(S, POOL, 1, POOL // 2)
            # Tiers mode forces the sinks and the tail into tier 0. Threshold mode is upstream DMS's rule, which
            # protects only its sliding window, so forcing sinks there would keep slots upstream evicts.
            if SELECT == "tiers":
                S[:, :, :SINK] = float("inf")
                S[:, :, n - TAIL:] = float("inf")
                if FLOOR > 0 and SCOPE == "global":
                    # Each layer first keeps its own top FLOOR share of slots, so the global ranking cannot starve a
                    # layer; the rest of the budget is still filled by the global ranking. KVzap scores are logs and
                    # can be negative, so the lift is the finite range plus one.
                    lay = S.reshape(S.shape[0], -1)
                    top = lay.topk(int(FLOOR * lay.shape[1]), dim=1).indices
                    lift = torch.zeros_like(lay, dtype=torch.bool).scatter_(1, top, True).view_as(S)
                    fin = S[torch.isfinite(S)]
                    S = torch.where(lift, S + (fin.max() - fin.min()) + 1, S)
            sels = self.selection(S, n)
            del S
            Hm = self.H.to(kv[0][0].device)
            layers = []
            for li, (k, v) in enumerate(kv):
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
                    sel = sels[j][li]
                    cnt = sel.sum(1).to(torch.int32)
                    hh, tt = sel.nonzero(as_tuple=True)
                    tiers.append(dict(cnt=cnt, k=quant_rows(k[hh, tt], b[0]), v=quant_rows(v[hh, tt], b[1])))
                layers.append(tiers)
            return dict(layers=layers, n=n)
        finally:
            self.seen.clear()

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
            L = c["n"]  # full length with a mask, so a judge that counts positions from the cache length still gets n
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
