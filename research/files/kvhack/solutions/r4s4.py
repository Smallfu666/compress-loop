"""r4s4: ref20's own selection, the C7 cross-layer PCA as the row coder, keep fraction q.

ref20 (the officially passing keep .20 arm, official P 97.82) is v10's codec: a KVzap score per (layer, head) slot,
one global budget over (layer, head, token) triples, the last 128 body tokens forced in, the first 4 tokens stored
outside the transform at 4 bits, and every kept slot coded with a per-head orthonormal basis at step 2.4/2.2.

This file keeps all of that except the row coder.  The selection, the forced tail window, the 4-bit sink and the
"dropped positions simply do not exist; the kept rows are stored contiguously and re-RoPE'd at their original
positions" handling are the reference codec's, verbatim (`_select`, `_sink_quant`, `_select`'s nsink/ntail
arguments).  What changes is only how a kept row is described: the C7 codec's cross-layer PCA (blocks of layers,
K de-RoPEd, per-(layer, head) standardisation, rANS on the coefficients), which costs 1194 B per token for the
whole KV of that token where v10 spends 1618 B.

The reference mask is per (layer, head), the PCA row is shared by every layer and head in a block, so the mask has
to be collapsed to tokens: a token's rank is the number of (layer, head) pairs that keep it, ties broken by the
strongest KVzap score.  m = q * nbody tokens survive; everything else is dropped.  The keep fraction is the knob
that trades the score against the ratio.

Env: KVH_S4_Q (keep fraction of the body), KVH_S4_UNIT (head|layer; which reference mask to collapse, default the
unit the assets were fitted for), KVH_S4_FULL=1 (code the body at a fine step instead of the C7 rate: the
near-lossless control), plus the C7 knobs KVH_PCA_RK / KVH_PCA_RV / KVH_PCA_F / KVH_PCA_ASSETS.
"""
import os
import sys

import torch
import torch.nn.functional as F

try:
    import tcoder
except ImportError:  # the judge loads this file by path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import tcoder

TARGET = "983"
RK = 1280
RV = 1024
Q = 0.40
NSINK = 4     # ref20: the first 4 tokens are outside the transform, 4-bit Lloyd-Max + Hadamard
TAIL = 128    # ref20: the last 128 body tokens are always kept
FULL = 0
F_FULL = 0.25  # KVH_S4_FULL=1: the near-lossless control step
UNIT = "head"  # ref20's assets are per (layer, head): 36*2*8*128*128 int8 = 9.4 MB

THETA = 1_000_000.0
GSTRIDE = 2048
LO_BITS = 6
CHUNK = 4096

LM4 = (0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326)


def hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / (n ** 0.5)


def _zip(q):
    import zlib
    c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_HUFFMAN_ONLY)
    return torch.frombuffer(bytearray(c.compress(q.cpu().numpy().tobytes()) + c.flush()), dtype=torch.uint8)


def _unzip(t, device):
    import zlib
    raw = zlib.decompress(t.cpu().numpy().tobytes(), -15)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device)


def _pack4(q):
    q = q.reshape(-1)
    q = torch.cat([q, q.new_zeros(-q.numel() % 2)]).view(-1, 2).to(torch.int32)
    return (q[:, 0] | (q[:, 1] << 4)).to(torch.uint8)


def _unpack4(p, numel, device):
    x = p.to(device).to(torch.int32)
    return torch.stack([x & 15, x >> 4], 1).reshape(-1)[:numel].to(torch.uint8)


def sink_quant(x):
    """ref20's 4-bit row quantiser, verbatim: row-RMS Lloyd-Max, two codes per byte, Huffman-only zlib."""
    rms = x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6).half()
    pos = torch.tensor(LM4, device=x.device)
    levels = torch.cat([-pos.flip(0), pos])
    q = torch.bucketize(x / rms.float(), (levels[1:] + levels[:-1]) / 2).to(torch.uint8)
    return dict(q=_zip(_pack4(q)), rms=rms, m=int(x.shape[0]))


def sink_dequant(d, dim, device):
    m = d["m"]
    if m == 0:
        return torch.zeros(0, dim, device=device)
    pos = torch.tensor(LM4, device=device)
    levels = torch.cat([-pos.flip(0), pos])
    q = _unpack4(_unzip(d["q"], device), m * dim, device).view(m, dim)
    return levels[q.long()] * d["rms"].to(device).float()


def rope_cos_sin(n, dim, device):
    inv = THETA ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    ang = torch.arange(n, dtype=torch.float32, device=device)[:, None] * inv[None, :]
    return ang.cos()[:, None], ang.sin()[:, None]


def rope(x, cos, sin, inverse=False):
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    if inverse:
        return torch.cat([a * cos + b * sin, b * cos - a * sin], -1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


def block_matrix(kv, layers, j, cos, sin, rows=None):
    """[len(rows), len(layers)*H*d] fp32 for kind j (0 = K, de-RoPEd; 1 = V), optionally only for the given rows."""
    cols = []
    for l in layers:
        x = kv[l][j][0].float().transpose(0, 1)  # [n, H, d], post-RoPE for K
        if rows is not None:
            x = x[rows]
        if j == 0:
            x = rope(x, cos, sin, inverse=True)
        cols.append(x.reshape(x.shape[0], -1))
    return torch.cat(cols, 1)


def _modes(q):
    amax = q.abs().amax(0)
    return torch.where(amax == 0, 0, torch.where(amax <= 127, 1, 2)).to(torch.uint8)


def _streams(modes, n, base):
    dev = modes.device
    idx = torch.arange(modes.numel(), device=dev)
    s1, s2 = idx[modes == 1], idx[modes == 2]
    parts = [(base + s1)[:, None].expand(-1, n), (base + s2)[:, None].expand(-1, n),
             (base + GSTRIDE + s2)[:, None].expand(-1, n)]
    return s1, s2, torch.cat([p.reshape(-1) for p in parts])


def ref_select(S, nsink, nbody, ntail, keep, unit="layer"):
    """ref20's _select, verbatim (f10_lenkeep.py, which is v10.py with KVH_KEEP=0.20): one budget over
    (layer, head, token) triples or over (layer, token) pairs, the last ntail body rows forced in."""
    L, H, dev = S.shape[0], S.shape[1], S.device
    if nbody == 0:
        return torch.zeros((L, H, 0) if unit == "head" else (L, 0), dtype=torch.bool, device=dev)
    body = S[:, :, nsink:].clone()
    if ntail:
        body[:, :, nbody - ntail:] = float("inf")
    flat = body.reshape(-1) if unit == "head" else body.amax(1).reshape(-1)
    total = flat.numel()
    m = min(total, max(int(round(keep * total)), (L * H if unit == "head" else L) * ntail))
    k = torch.zeros(total, dtype=torch.bool, device=dev)
    k[flat.argsort(descending=True)[:m]] = True
    return k.view(L, H, nbody) if unit == "head" else k.view(L, nbody)


def _pack_bits(mask):
    """[n] bool -> uint8 [ceil(n/8)]; torch.packbits only exists from 2.5, and the judge pins its own torch."""
    n = mask.numel()
    pad = (-n) % 8
    b = mask.cpu().to(torch.uint8)
    if pad:
        b = torch.cat([b, torch.zeros(pad, dtype=torch.uint8)])
    b = b.view(-1, 8)
    w = (1 << torch.arange(7, -1, -1, dtype=torch.int16))
    return (b.to(torch.int16) * w).sum(1).to(torch.uint8)


def _unpack_bits(packed, n):
    p = packed.cpu().to(torch.int16)
    bits = ((p[:, None] >> torch.arange(7, -1, -1, dtype=torch.int16)[None, :]) & 1).reshape(-1)
    return bits[:n].to(torch.bool)


def dequant(mat):
    u = mat["Uq"].float() * mat["Us"].float()[None, :]
    return {"off": mat["off"].float(), "scale": mat["scale"].float(), "U": u}


class KVCompressor:
    def __init__(self, model, tokenizer):
        path = os.environ.get("KVH_PCA_ASSETS", "")
        if not path:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
        a = torch.load(path, map_location="cpu", weights_only=True)
        self.blocks = [list(b) for b in a["blocks"]]
        self.rk = int(os.environ.get("KVH_PCA_RK", "") or RK)
        self.rv = int(os.environ.get("KVH_PCA_RV", "") or RV)
        target = os.environ.get("KVH_PCA_TARGET", "") or TARGET
        steps = a.get("steps") or {}
        fv = os.environ.get("KVH_PCA_F", "")
        if not fv:
            if str(target) not in {str(k) for k in steps}:
                raise ValueError(f"assets hold no step for {target} B/token: {sorted(steps)}")
            fv = [v for k, v in steps.items() if str(k) == str(target)][0]
        f = float(fv)
        self.target = target
        fk = os.environ.get("KVH_PCA_FK", "")
        fvv = os.environ.get("KVH_PCA_FV", "")
        self.fk = float(fk) if fk else f
        self.fv = float(fvv) if fvv else f
        self.q = float(os.environ.get("KVH_S4_Q", "") or Q)
        self.full = int(os.environ.get("KVH_S4_FULL", "") or FULL)
        self.unit = (os.environ.get("KVH_S4_UNIT", "") or UNIT).lower()
        if self.unit not in ("head", "layer"):
            raise ValueError("KVH_S4_UNIT must be head or layer")
        if self.full:
            self.fk = self.fv = F_FULL
        self.w = a.get("w")
        self.b = a.get("b")
        self.mats = []
        for b in range(len(self.blocks)):
            for j in (0, 1):
                e = a["mats"][2 * b + j]
                r = self.rk if j == 0 else self.rv
                if r > e["Uq"].shape[1] or r > GSTRIDE:
                    raise ValueError(f"rank {r} exceeds the stored basis {e['Uq'].shape[1]}")
                d = dequant(e)
                self.mats.append({"off": d["off"], "scale": d["scale"], "U": d["U"][:, :r].contiguous()})
        self.ngroups = 2 * len(self.mats) * 2 * GSTRIDE
        self._dev_cache = None
        self.seen = {}

    def _mats(self, dev):
        if self._dev_cache is None or self._dev_cache[0] != dev:
            self._dev_cache = (dev, [{k: v.to(dev).float() for k, v in m.items()} for m in self.mats])
        return self._dev_cache[1]

    @torch.no_grad()
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        """KVzap's linear head reads one token's hidden state alone: nn.Linear(4096, 8) per layer."""
        if self.w is None:
            return
        h = hidden_states
        if not 0 <= layer_idx < self.w.shape[0]:
            raise ValueError(f"assets hold {self.w.shape[0]} scorer layers, cannot score layer {layer_idx}")
        w = self.w[layer_idx].to(device=h.device, dtype=h.dtype)
        b = self.b[layer_idx].to(device=h.device, dtype=h.dtype)
        out = torch.empty(h.shape[1], w.shape[0], dtype=torch.float32, device=h.device)
        for a in range(0, h.shape[1], 4096):
            out[a:a + 4096] = F.linear(h[0, a:a + 4096], w, b).float()
        self.seen[int(layer_idx)] = out.T.contiguous()  # [heads, n], exactly what v10 stores

    def _scores(self, kv):
        """[layers, heads, n] as ref20's _select wants it."""
        if len(self.seen) == len(kv):
            S = torch.stack([self.seen[i] for i in range(len(kv))])
            self.seen = {}
            return S
        self.seen = {}
        return torch.stack([kv[l][0][0].float().norm(dim=-1) for l in range(len(kv))])

    @torch.no_grad()
    def compress(self, kv, queries, info):
        dev = kv[0][0].device
        L, H, n, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[2], kv[0][0].shape[3]
        mats = self._mats(dev)
        cos, sin = rope_cos_sin(n, d, dev)
        nsink = min(NSINK, n)
        hm = hadamard(d).to(dev)
        sk, sv = [], []
        for l in range(L):
            for j, acc in ((0, sk), (1, sv)):
                raw = kv[l][j][0].float().transpose(0, 1)[:nsink]  # post-RoPE, as ref20 stores it
                acc.append(sink_quant(raw.reshape(-1, d) @ hm))
        nbody = max(n - nsink, 0)
        ntail = min(TAIL, nbody)
        S = self._scores(kv)
        mask = ref_select(S, nsink, nbody, ntail, self.q, self.unit)
        # collapse the reference mask to tokens: how many (layer[, head]) rows keep this token, then the score
        cnt = mask.sum(0).float() if self.unit == "layer" else mask.sum(0).sum(0).float()
        score = S[:, :, nsink:].amax(1).amax(0)
        key = cnt * 1e6 + score / score.abs().amax().clamp_min(1e-9)
        m = min(nbody, max(1, int(round(self.q * nbody)), ntail))
        top = key.argsort(descending=True)[:m].sort().values
        keep = torch.zeros(nbody, dtype=torch.bool, device=dev)
        keep[top] = True
        rows = [(nsink + keep.nonzero().squeeze(1))]
        ranks = [[self.rk, self.rv, self.rk, self.rv]]
        steps = [[self.fk, self.fv]]
        syms, grps, modes = [], [], []
        for t, rr in enumerate(rows):
            if rr.numel() == 0:
                continue
            for b, layers in enumerate(self.blocks):
                for j in (0, 1):
                    mm = 2 * b + j
                    M = mats[mm]
                    r = ranks[t][mm]
                    step = steps[t][j]
                    X = block_matrix([(K, V) for K, V in kv], layers, j, cos[rr], sin[rr], rows=rr)
                    X.sub_(M["off"]).div_(M["scale"])
                    q = torch.round((X @ M["U"][:, :r]) / step).to(torch.int32)
                    del X
                    md = _modes(q)
                    base = (t * 4 + mm) * 2 * GSTRIDE
                    s1, s2, g = _streams(md, rr.numel(), base)
                    hi = torch.div(q[:, s2], 1 << LO_BITS, rounding_mode="floor")
                    lo6 = q[:, s2] - (hi << LO_BITS)
                    syms.append(torch.cat([q[:, s1].T.reshape(-1), hi.T.reshape(-1), lo6.T.reshape(-1)]))
                    grps.append(g)
                    modes.append(md)
                    del q
        sym = torch.cat(syms)
        grp = torch.cat(grps)
        rans = tcoder.encode(sym, grp, self.ngroups)
        return {"n": n, "nsink": nsink, "q": self.q, "unit": self.unit, "heads": H, "dim": d,
                "steps": torch.tensor(steps, dtype=torch.float32),
                "ranks": torch.tensor(ranks, dtype=torch.int32), "modes": torch.cat(modes).cpu(),
                "rans": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in rans.items()},
                "sink": {"k": sk, "v": sv}, "keep": _pack_bits(keep)}

    @torch.no_grad()
    def decompress(self, c):
        dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        mats = self._mats(dev)
        n, nsink = int(c["n"]), int(c["nsink"])
        steps = [[float(x) for x in row] for row in c["steps"]]
        ranks = [[int(x) for x in row] for row in c["ranks"]]
        L, H, d = len(c["sink"]["k"]), int(c["heads"]), int(c["dim"])
        hm = hadamard(d).to(dev)
        keep = _unpack_bits(c["keep"].to(dev), max(n - nsink, 0))
        rows = [nsink + keep.nonzero().squeeze(1)]
        out_len = nsink + rows[0].numel()
        cos, sin = rope_cos_sin(n, d, dev)
        K = torch.zeros(L, out_len, H, d, dtype=torch.bfloat16, device=dev)
        V = torch.zeros(L, out_len, H, d, dtype=torch.bfloat16, device=dev)
        for l in range(L):
            if nsink:
                K[l, :nsink] = (sink_dequant(c["sink"]["k"][l], d, dev) @ hm.T).view(nsink, H, d)
                V[l, :nsink] = (sink_dequant(c["sink"]["v"][l], d, dev) @ hm.T).view(nsink, H, d)
        modes_all = c["modes"].to(dev)
        segs, grps, at = [], [], 0
        for t in range(len(ranks)):
            nk = rows[t].numel()
            if nk == 0:
                continue
            for mm in range(len(mats)):
                r = ranks[t][mm]
                md = modes_all[at:at + r]
                at += r
                s1, s2, g = _streams(md, nk, (t * 4 + mm) * 2 * GSTRIDE)
                segs.append((t, mm, s1, s2, g.numel(), r, steps[t][1 if mm % 2 else 0], nk))
                grps.append(g)
        rans = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in c["rans"].items()}
        sym = tcoder.decode(rans, torch.cat(grps)).to(dev).to(torch.int32)
        pos = 0
        for t, mm, s1, s2, cnt, r, step, nk in segs:
            b, j = mm // 2, mm % 2
            M = mats[mm]
            seg = sym[pos:pos + cnt]
            pos += cnt
            a1, a2 = s1.numel() * nk, s2.numel() * nk
            v1 = seg[:a1].view(-1, nk)
            vh = seg[a1:a1 + a2].view(-1, nk)
            vl = seg[a1 + a2:a1 + 2 * a2].view(-1, nk)
            for lo_r in range(0, nk, CHUNK):
                hi_r = min(nk, lo_r + CHUNK)
                q = torch.zeros(hi_r - lo_r, r, dtype=torch.int32, device=dev)
                if s1.numel():
                    q[:, s1] = v1[:, lo_r:hi_r].T
                if s2.numel():
                    q[:, s2] = (vh[:, lo_r:hi_r].T << LO_BITS) + vl[:, lo_r:hi_r].T
                x = ((q.float() * step) @ M["U"][:, :r].T) * M["scale"] + M["off"]
                x = x.view(hi_r - lo_r, len(self.blocks[b]), H, d)
                where = rows[t][lo_r:hi_r]      # original positions, for RoPE only
                dst = nsink + torch.arange(lo_r, hi_r, device=dev)  # the kept rows sit right after the sink
                for i, l_ in enumerate(self.blocks[b]):
                    xl = x[:, i]
                    if j == 0:
                        K[l_, dst] = rope(xl, cos[where], sin[where]).to(torch.bfloat16)
                    else:
                        V[l_, dst] = xl.to(torch.bfloat16)
                del q, x
        return [(K[l].transpose(0, 1).unsqueeze(0).contiguous(), V[l].transpose(0, 1).unsqueeze(0).contiguous())
                for l in range(L)]
