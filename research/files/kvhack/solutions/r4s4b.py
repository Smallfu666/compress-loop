"""r4s4b: ref20's selection with its own per-(layer, head) basis truncated to rank R.

f10_lenkeep.py is the reference codec (v10, keep .20, official P 97.82): one KVzap budget over (layer, head, token)
triples, the last 128 body tokens forced, the first 4 tokens 4-bit outside the transform, and each kept row projected
on its own fitted per-head basis at step 2.4/2.2 with a variance-binned rANS.  Nothing here changes the selection or
the dropped-position handling; the only change is that a row's coefficients stop after coordinate R, i.e. the
lowest-variance coordinates are not coded at all instead of being rounded at the same step.  R = 128 is the reference
codec.  Truncating rank, rather than coarsening the step, keeps the top coordinates exact: at 300x the budget is
4.3 B per (layer, head, kind) row, about rank 24 at the same step.

Env: KVH_S4B_R (rank kept per (layer, head) row; 128 = the reference codec), KVH_KEEP (fraction of (layer, head,
token) slots), KVH_STEP_K / KVH_STEP_V / KVH_TAILSTEP, KVH_ASSETS.
"""

import json
import math
import os
import sys
import zlib

import torch
import torch.nn.functional as F

try:
    import tcoder
except ImportError:  # the judge loads this file by path, so its directory is not on sys.path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import tcoder


def parse_spec(s):
    """'4k:.20,8k:.17,16k:.14' -> [(4096, 0.20), (8192, 0.17), (16384, 0.14)], sorted by length."""
    knots = []
    for part in s.replace(" ", "").split(","):
        if not part:
            continue
        tag, _, val = part.partition(":")
        if not val:
            raise ValueError(f"keep spec item {part!r} is not <length>:<keep>")
        mult = {"k": 1024, "m": 1 << 20}.get(tag[-1].lower(), 1)
        num = tag[:-1] if mult > 1 else tag
        knots.append((int(float(num) * mult), float(val)))
    if not knots:
        return []
    knots.sort()
    for _, k in knots:
        if not 0.0 < k <= 1.0:
            raise ValueError(f"keep {k} is outside (0, 1]")
    return knots


def keep_at(knots, n):
    """Piecewise linear in n, held at the end values.  n is the real prefilled context length."""
    if n <= knots[0][0]:
        return knots[0][1]
    if n >= knots[-1][0]:
        return knots[-1][1]
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if x0 <= n <= x1:
            return y0 + (y1 - y0) * (n - x0) / (x1 - x0)
    return knots[-1][1]

THETA = 1_000_000.0
SINK = 4  # first tokens: v8's 4-bit row quantiser, outside the transform
TAIL = 128  # last tokens: always kept, coded with a smaller step
NGRP = 50  # 25 groups per vector kind: clamp(bin, -4, 20) + 4, plus 25 for V
BIN_LO, BIN_HI = -4, 20
LM4 = (0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326)


def hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def rope_cos_sin(n, dim, device):
    # [n, 1, dim/2], to broadcast against a [n, heads, dim/2] half whose first axis is the position
    inv = THETA ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    ang = torch.arange(n, dtype=torch.float32, device=device)[:, None] * inv[None, :]
    return ang.cos()[:, None], ang.sin()[:, None]


def rope(x, cos, sin, inverse=False):
    # Halves, not interleaved pairs: Qwen3 uses rotate_half with duplicated frequencies.
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    if inverse:  # undo x -> x*cos + rotate_half(x)*sin
        return torch.cat([a * cos + b * sin, b * cos - a * sin], -1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


def _zip(q):
    # Kept as a uint8 tensor: torch.save (pickle protocol 2) stores bytes as latin-1, which UTF-8 doubles.
    c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_HUFFMAN_ONLY)
    return torch.frombuffer(bytearray(c.compress(q.cpu().numpy().tobytes()) + c.flush()), dtype=torch.uint8)


def _unzip(t, device):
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
    """v8's quant_rows(x, 4): row-RMS Lloyd-Max at 4 bits, two codes per byte, Huffman-only zlib."""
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


def pack_mask(m):
    rows, n = m.shape
    if n == 0:
        return torch.zeros(rows, 0, dtype=torch.uint8, device=m.device)
    pad = (-n) % 8
    if pad:
        m = torch.cat([m, m.new_zeros(rows, pad)], 1)
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.int16, device=m.device)
    return (m.to(torch.int16).view(rows, -1, 8) * w).sum(-1).to(torch.uint8)


def unpack_mask(p, rows, n):
    if n == 0:
        return torch.zeros(rows, 0, dtype=torch.bool, device=p.device)
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.int16, device=p.device)
    return ((p.to(torch.int16)[:, :, None] & w) > 0).reshape(rows, -1)[:, :n]


def _nbytes(x):
    if isinstance(x, torch.Tensor):
        return x.numel() * x.element_size()
    if isinstance(x, dict):
        return sum(_nbytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(_nbytes(v) for v in x)
    return 0


def load_assets(path):
    # Every fixed parameter is in one file (built by tools/pack_v10.py) rather than recomputed: __init__ has to be
    # deterministic in both judge processes, and the judge allows exactly one assets file.
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"v10 needs its fixed parameters at {path}; build them with kvhack/tools/pack_v10.py, or set KVH_ASSETS "
            "to that assets.pt")
    a = torch.load(path, map_location="cpu", weights_only=True)
    w, b = a["w"].float().contiguous(), a["b"].float().contiguous()
    if w.dim() != 3 or b.shape != w.shape[:2]:
        raise ValueError(f"{path}: expected w [layers, kv_heads, hidden] and b [layers, kv_heads], "
                         f"got {tuple(w.shape)} and {tuple(b.shape)}")
    q, scale, var, unit = a["q"], a["scale"], a["var"], a["unit"]
    if q.dtype != torch.int8 or q.dim() not in (4, 5) or q.shape[1] != 2 or q.shape[-1] != q.shape[-2]:
        raise ValueError(f"{path}: q must be int8 [layers, 2, (heads), dim, dim], "
                         f"got {q.dtype} {tuple(q.shape)}")
    if unit not in ("head", "layer") or (unit == "head") != (q.dim() == 5):
        raise ValueError(f"{path}: unit {unit!r} does not match q {tuple(q.shape)}")
    if tuple(scale.shape) != tuple(q.shape[:-2]) + (q.shape[-1],):
        raise ValueError(f"{path}: scale must hold one value per column, got {tuple(scale.shape)} "
                         f"for q {tuple(q.shape)}")
    if tuple(var.shape) != tuple(q.shape[:-1]):
        raise ValueError(f"{path}: var must be [layers, 2, (heads), dim], got {tuple(var.shape)}")
    if q.shape[0] != w.shape[0]:
        raise ValueError(f"{path}: {w.shape[0]} scorer layers but {q.shape[0]} basis layers")
    return dict(w=w, b=b, q=q, scale=scale.float(), var=var.float(), unit=unit)


def orthonormal(q, scale, dev):
    """int8 basis * per-column scale, re-orthonormalised one matrix at a time.

    QR turns the rounded copy back into an exactly orthonormal basis, and flipping the columns whose R diagonal is
    negative pins the direction, so the two judge processes build the same basis from the same file.
    """
    B = q.to(device=dev).float() * scale.to(device=dev).float().unsqueeze(-2)
    flat = B.reshape(-1, B.shape[-2], B.shape[-1])
    out = torch.empty_like(flat)
    for i in range(flat.shape[0]):
        Q, R = torch.linalg.qr(flat[i].double())
        out[i] = Q.to(torch.float32) * torch.where(R.diagonal() < 0, -1.0, 1.0).to(torch.float32)
    return out.view(B.shape)


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        self.keep = float(os.environ.get("KVH_KEEP", "0.2"))
        self.rank = int(os.environ.get("KVH_S4B_R", "0") or 0)  # 0 = every coordinate (the reference codec)
        self.spec = parse_spec(os.environ.get("KVH_KEEP_SPEC", ""))
        self.step = (float(os.environ.get("KVH_STEP_K", "0.5")), float(os.environ.get("KVH_STEP_V", "0.7")))
        self.tailstep = float(os.environ.get("KVH_TAILSTEP", "0.5"))
        self.rownorm = os.environ.get("KVH_ROWNORM", "0") == "1"
        self.log = os.environ.get("KVH_LOG", "")
        if model is not None:
            cfg = model.config
            theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]
            if float(theta) != THETA:
                raise ValueError(f"the transform assumes RoPE theta {THETA}, this model uses {float(theta)}")
        path = os.environ.get("KVH_ASSETS", "")
        if not path:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
        a = load_assets(path)
        self.w, self.b, self.unit = a["w"], a["b"], a["unit"]
        self.q, self.scale, self.var = a["q"], a["scale"], a["var"]  # int8 [layers, 2, (heads), dim, dim]
        self._on, self._B, self._V = None, None, None
        if model is not None:
            # The judge does not time __init__, and the first item should not pay for 72 QR factorizations.
            self._dev(next(model.parameters()).device)
        self.seen = {}  # layer -> scores [kv_heads, n] of the last prefill, dropped by compress()

    def _dev(self, dev):
        # Only the group this instance uses is ever built, once per device.
        if self._on != dev:
            self._B = orthonormal(self.q, self.scale, dev)
            self._V = self.var.to(dev).float()
            self._on = dev
        return self._B, self._V

    def _check(self, L, H, d):
        want_q = (L, 2, H, d, d) if self.unit == "head" else (L, 2, H * d, H * d)
        want_v = (L, 2, H, d) if self.unit == "head" else (L, 2, H * d)
        if tuple(self.q.shape) != want_q or tuple(self.var.shape) != want_v:
            raise ValueError(f"assets.pt holds {tuple(self.q.shape)} and {tuple(self.var.shape)}, "
                             f"this cache needs {want_q} and {want_v}")

    @torch.no_grad()
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        # KVzap's linear head reads one token's hidden state alone, so the score can be taken here instead of
        # keeping 36 layers of hidden states (4.8 GB at 16k) alive until compress().
        h = hidden_states
        if not 0 <= layer_idx < self.w.shape[0]:
            raise ValueError(f"assets.pt holds {self.w.shape[0]} layers, so it cannot score layer {layer_idx}")
        if h.shape[-1] != self.w.shape[2]:
            raise ValueError(f"assets.pt scores hidden size {self.w.shape[2]}, this model's is {h.shape[-1]}")
        # Upstream casts the linear to the hidden dtype (kvzap_press.py:81), so the judge's score is a bf16 matmul
        # result; running it any other way would rank different slots. Widening afterwards keeps the scores exact.
        w = self.w[layer_idx].to(device=h.device, dtype=h.dtype)
        b = self.b[layer_idx].to(device=h.device, dtype=h.dtype)
        out = torch.empty(h.shape[1], w.shape[0], dtype=torch.float32, device=h.device)
        for a in range(0, h.shape[1], 4096):
            out[a:a + 4096] = F.linear(h[0, a:a + 4096], w, b).float()
        self.seen[int(layer_idx)] = out.T.contiguous()

    def _scores(self, kv):
        n, Hn = kv[0][0].shape[2], kv[0][0].shape[1]
        if not self.seen:
            raise RuntimeError("v10 takes its scores from observe_prefill; the judge calls it during prefill and "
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

    def _select(self, S, nsink, nbody, ntail):
        # Keep mask over the body: [layers, heads, nbody] for head units, [layers, nbody] for layer units.
        L, H, dev = S.shape[0], S.shape[1], S.device
        if nbody == 0:
            return torch.zeros((L, H, 0) if self.unit == "head" else (L, 0), dtype=torch.bool, device=dev)
        body = S[:, :, nsink:].clone()
        if ntail:
            body[:, :, nbody - ntail:] = float("inf")
        # head: one budget for the whole model, so heads and layers compete and the forced tail keeps each alive.
        # layer: one budget for (layer, token), the score being the strongest head's, so a whole layer keeps a token.
        flat = body.reshape(-1) if self.unit == "head" else body.amax(1).reshape(-1)
        total = flat.numel()
        m = min(total, max(int(round(self.keep * total)), (L * H if self.unit == "head" else L) * ntail))
        keep = torch.zeros(total, dtype=torch.bool, device=dev)
        keep[flat.argsort(descending=True)[:m]] = True
        return keep.view(L, H, nbody) if self.unit == "head" else keep.view(L, nbody)

    def _layout(self, mask, ntail, steps, tstep, H, var):
        """Per layer, K then V, all heads at once: the rows to code, in coding order head -> row -> column.

        Heads keep different rows, so their kept tokens are concatenated into one flat row axis, head-major and
        ascending inside a head; the last `ntail` kept rows of a head are its tail rows, so one row axis carries
        both row classes.  A single [rows, dim] column mask then flattens to the symbol order a per-head loop gave.
        """
        unit = "layer" if mask.dim() == 2 else "head"
        nvec, dev = (1 if unit == "layer" else H), mask.device
        out = []
        for l in range(mask.shape[0]):
            if unit == "head":
                # one nonzero for the layer: the [heads, tokens] mask is head-major, so the pairs are already sorted
                pair = mask[l].nonzero()
                head, rows = pair[:, 0], pair[:, 1]
                Rl = torch.bincount(head, minlength=nvec).tolist()
            else:
                rows = mask[l].nonzero().squeeze(1)
                head = torch.zeros_like(rows)
                Rl = [rows.numel()]
            # (start, body end, end) of each head's rows; the last min(ntail, R) rows of a head are its tail rows
            spans, off = [], 0
            for Rh in Rl:
                spans.append((off, off + Rh - min(ntail, Rh), off + Rh))
                off += Rh
            body = torch.cat([torch.arange(b - a, device=dev) < m - a for a, m, b in spans])
            recs = []
            for j in (0, 1):
                cb, gb, ct, gt = self._groups(var[l, j].view(nvec, -1), steps[j], tstep[j], 25 if j else 0)
                # how many columns each head codes, and where its slice of the compacted group vector starts
                ncb, nct = torch.stack([cb.sum(-1), ct.sum(-1)]).tolist()
                recs.append(dict(rows=rows, head=head, body=body, Rl=Rl, spans=spans, cb=cb, ct=ct,
                                 gb=gb, gt=gt, ncb=ncb, nct=nct,
                                 gb_at=[sum(ncb[:h]) for h in range(nvec)], gt_at=[sum(nct[:h]) for h in range(nvec)]))
            out.append(recs)
        return out

    def _codes(self, rec, step, tstep):
        """One (layer, K/V) block's coded-column mask and per-row step."""
        nrow, dev = rec["head"].numel(), rec["head"].device
        cmask = torch.empty((nrow, rec["cb"].shape[1]), dtype=torch.bool, device=dev)
        for h, (a, m, b) in enumerate(rec["spans"]):
            cmask[a:m] = rec["cb"][h]  # a broadcast row, not a gather: a head's rows are contiguous
            cmask[m:b] = rec["ct"][h]
        if self.rank > 0:  # coordinates beyond R are never coded, so they never occupy a symbol
            cmask[:, self.rank:] = False
        stepr = torch.where(rec["body"], torch.tensor(float(step), device=dev),
                            torch.tensor(float(tstep), device=dev))
        return cmask, stepr

    def _grps(self, rec):
        """The group id of every symbol, in the order the column mask flattens the block (head -> row -> column)."""
        parts = []
        for h, (a, m, b) in enumerate(rec["spans"]):
            cb, ct = rec["gb_at"][h], rec["gt_at"][h]
            parts += [rec["gb"][cb:cb + rec["ncb"][h]].repeat(m - a),
                      rec["gt"][ct:ct + rec["nct"][h]].repeat(b - m)]
        return torch.cat(parts)

    def _groups(self, var, step, tstep, base):
        # bin = half-octaves between a coordinate's fixed spread and the step; below BIN_LO rounding is always zero.
        # Every op is elementwise in float64, so taking a layer's heads together keeps each value's bits.
        v = var.double().clamp_min(1e-24).sqrt()
        b = (2 * (v / step).log2()).round().long()
        t = (2 * (v / tstep).log2()).round().long()
        cb, ct = b >= BIN_LO, t >= BIN_LO
        if self.rank > 0:  # coordinates past the rank carry no symbol, so they get no group either
            cb[:, self.rank:] = False
            ct[:, self.rank:] = False
        gb = (b.clamp(BIN_LO, BIN_HI) + 4 + base)[cb].to(torch.uint8)
        gt = (t.clamp(BIN_LO, BIN_HI) + 4 + base)[ct].to(torch.uint8)
        return cb, gb, ct, gt

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n, dev = kv[0][0].shape[2], kv[0][0].device
        if self.spec:
            self.keep = keep_at(self.spec, n)
        L, H, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[3]
        self._check(L, H, d)
        B, var = self._dev(dev)
        # A layer unit is the same code with one vector per layer: the heads' dims laid end to end.
        dv = H * d if self.unit == "layer" else d
        nsink, nbody = min(SINK, n), max(n - SINK, 0)
        ntail = min(TAIL, nbody)
        steps, tstep = self.step, (self.step[0] * self.tailstep, self.step[1] * self.tailstep)
        try:
            mask = self._select(self._scores(kv), nsink, nbody, ntail)
            layout = self._layout(mask, ntail, steps, tstep, H, var)
            hm = hadamard(d).to(dev)
            cos, sin = rope_cos_sin(n, d, dev)
            mus, ss, sk, sv, rn, syms, grps = [], [], [], [], [], [], []
            err = torch.zeros(2, dtype=torch.float64, device=dev) if self.log else None
            den = torch.zeros(2, dtype=torch.float64, device=dev) if self.log else None
            for l, (K, V) in enumerate(kv):
                raw = [K[0].float().transpose(0, 1), V[0].float().transpose(0, 1)]  # [tokens, heads, dim], post-RoPE
                if nsink:
                    sk.append(sink_quant(raw[0][:nsink].reshape(-1, d) @ hm))
                    sv.append(sink_quant(raw[1][:nsink].reshape(-1, d) @ hm))
                raw[0] = rope(raw[0], cos, sin, inverse=True)
                xs, ml, sl = [], [], []
                for j in (0, 1):
                    if nbody:
                        mu = raw[j][nsink:].mean(0)
                        s = (raw[j][nsink:] - mu).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
                        xs.append((raw[j][nsink:] - mu) / s[None, :, None])
                    else:
                        mu, s = torch.zeros(H, d, device=dev), torch.ones(H, device=dev)
                        xs.append(torch.zeros(0, H, d, device=dev))
                    ml.append(mu.half())
                    sl.append(s.half())
                mus.append(torch.stack(ml))
                ss.append(torch.stack(sl))
                for j in (0, 1):
                    rec = layout[l][j]
                    nrow = rec["rows"].numel()
                    if nrow == 0:
                        continue
                    cmask, stepr = self._codes(rec, steps[j], tstep[j])
                    x0 = xs[j][rec["rows"], rec["head"]] if self.unit == "head" \
                        else xs[j][rec["rows"]].reshape(nrow, dv)
                    xr, g = x0, None
                    if self.rownorm:
                        # One code per row: the step is absolute, so a row's own scale has to be stored with it.
                        code = (8 * x0.pow(2).mean(1).sqrt().clamp_min(1e-6).log2()).round().clamp(-128, 127)
                        g = torch.exp2(code.to(torch.int8).float() / 8)
                        xr = x0 / g[:, None]
                        rn.append(code.to(torch.int8))
                    # One gemm per head: a batched gemm is not the same product, bit for bit, on every backend.
                    y = torch.zeros(nrow, dv, device=dev)
                    R = self.rank if self.rank > 0 else dv
                    for h, (a, m, b) in enumerate(rec["spans"]):
                        if b > a:
                            y[a:b, :R] = xr[a:b] @ (B[l, j, h] if self.unit == "head" else B[l, j])[:, :R]
                    q = (y / stepr[:, None]).round().clamp(-32767, 32767)
                    syms.append(q[cmask].to(torch.int16))
                    grps.append(self._grps(rec))
                    if self.log:
                        e = (q * stepr[:, None] - y).pow(2)
                        if g is not None:
                            e = e * g[:, None].pow(2)
                        s_f, mu_f = sl[j].float(), ml[j].float()
                        if self.unit == "head":
                            err[j] += (e.sum(1).double() * s_f[rec["head"]].double().pow(2)).sum()
                            den[j] += (x0 * s_f[rec["head"]][:, None] + mu_f[rec["head"]]).pow(2).double().sum()
                        else:
                            err[j] += (e.double() * s_f.double().pow(2).repeat_interleave(d)).sum()
                            den[j] += (x0.view(nrow, H, d) * s_f[None, :, None] + mu_f[None]).pow(2).double().sum()
            sym = torch.cat(syms) if syms else torch.zeros(0, dtype=torch.int16, device=dev)
            grp = torch.cat(grps) if grps else torch.zeros(0, dtype=torch.uint8, device=dev)
            rows = L * H if self.unit == "head" else L
            obj = dict(rans=tcoder.encode(sym, grp, NGRP) if sym.numel() else None,
                       mask=pack_mask(mask.reshape(rows, nbody)), unit=int(self.unit == "layer"),
                       layers=L, heads=H, dim=d, n=n, nsink=nsink, ntail=ntail,
                       mu=torch.stack(mus), s=torch.stack(ss), sink=dict(k=sk, v=sv),
                       rn=torch.cat(rn) if rn else None,
                       steps=torch.tensor([int(round(steps[0] * 1e4)), int(round(steps[1] * 1e4)),
                                           int(round(self.tailstep * 1e4))], dtype=torch.int64))
            if self.log:
                rel = (err / den.clamp_min(1e-12)).tolist()
                with open(self.log, "a") as f:
                    f.write(json.dumps(dict(
                        n=n, kept=float(mask.float().mean()) if mask.numel() else 0.0,
                        rans=_nbytes(obj["rans"]), mask=_nbytes(obj["mask"]),
                        ms=_nbytes(obj["mu"]) + _nbytes(obj["s"]), sink=_nbytes(obj["sink"]),
                        rn=_nbytes(obj["rn"]), other=0,
                        rel_k=rel[0], rel_v=rel[1])) + "\n")
            return obj
        finally:
            self.seen.clear()

    @torch.no_grad()
    def decompress(self, c):
        dev = c["mu"].device
        L, H, d, n = c["layers"], c["heads"], c["dim"], c["n"]
        nsink, ntail = c["nsink"], c["ntail"]
        nbody = n - nsink
        if bool(c["unit"]) != (self.unit == "layer"):
            raise ValueError(f"the object was written for unit {'layer' if c['unit'] else 'head'}, "
                             f"the assets hold {self.unit}")
        self._check(L, H, d)
        B, var = self._dev(dev)
        dv = H * d if self.unit == "layer" else d
        st = c["steps"].float()
        steps = (float(st[0]) / 1e4, float(st[1]) / 1e4)
        tstep = tuple(x * float(st[2]) / 1e4 for x in steps)
        nrows = L * H if self.unit == "head" else L
        mask = unpack_mask(c["mask"], nrows, nbody)
        mask = mask.view(L, H, nbody) if self.unit == "head" else mask.view(L, nbody)
        layout = self._layout(mask, ntail, steps, tstep, H, var)
        grps, at = [], 0
        for l in range(L):
            for j in (0, 1):
                rec = layout[l][j]
                cmask, stepr = self._codes(rec, steps[j], tstep[j])
                grp = self._grps(rec)
                rec.update(cmask=cmask, stepr=stepr, at=at, nsym=grp.numel())
                grps.append(grp)
                at += rec["nsym"]
        sym = tcoder.decode(c["rans"], torch.cat(grps)).to(dev) if at else \
            torch.zeros(0, dtype=torch.int16, device=dev)
        cos, sin = rope_cos_sin(n, d, dev)
        hm = hadamard(d).to(dev)
        rn_at = 0
        out = []
        for l in range(L):
            K = torch.zeros(H, n, d, device=dev)
            V = torch.zeros(H, n, d, device=dev)
            if nsink:
                K[:, :nsink] = (sink_dequant(c["sink"]["k"][l], d, dev) @ hm.T).view(nsink, H, d).permute(1, 0, 2)
                V[:, :nsink] = (sink_dequant(c["sink"]["v"][l], d, dev) @ hm.T).view(nsink, H, d).permute(1, 0, 2)
            for j in (0, 1):
                rec = layout[l][j]
                nrow = rec["rows"].numel()
                if nrow == 0:
                    continue
                y = torch.zeros(nrow, dv, device=dev)
                if rec["nsym"]:
                    y[rec["cmask"]] = sym[rec["at"]:rec["at"] + rec["nsym"]].float()
                    y = y * rec["stepr"][:, None]  # zeros stay zero, so the dense block carries the coded rows
                x = torch.empty(nrow, dv, device=dev)
                for h, (a, m, b) in enumerate(rec["spans"]):
                    if b > a:
                        x[a:b] = y[a:b] @ (B[l, j, h].T if self.unit == "head" else B[l, j].T)
                if c["rn"] is not None:
                    x = x * torch.exp2(c["rn"][rn_at:rn_at + nrow].to(dev).float() / 8)[:, None]
                    rn_at += nrow
                mu, s = c["mu"][l, j].float(), c["s"][l, j].float()
                if self.unit == "head":
                    # per head, so the scale is a scalar and the block needs no per-row gather
                    for h, (a, m, b) in enumerate(rec["spans"]):
                        if b > a:
                            raw = x[a:b] * s[h] + mu[h]
                            if j == 0:
                                pos = nsink + rec["rows"][a:b]
                                raw = rope(raw, cos[pos, 0], sin[pos, 0])
                            (K if j == 0 else V)[h, nsink:nsink + b - a] = raw
                else:
                    raw = x.view(nrow, H, d) * s[None, :, None] + mu[None]
                    if j == 0:
                        pos = nsink + rec["rows"]
                        raw = rope(raw, cos[pos], sin[pos])
                    (K if j == 0 else V)[:, nsink:nsink + nrow] = raw.permute(1, 0, 2)
            Rl = layout[l][0]["Rl"]
            cnt = torch.full((H,), nsink + Rl[0], dtype=torch.long, device=dev) if self.unit == "layer" \
                else nsink + torch.tensor(Rl, dtype=torch.long, device=dev)
            mask_out = torch.arange(n, device=dev)[None, :] < cnt[:, None]
            out.append((K[None].bfloat16(), V[None].bfloat16(), mask_out[None]))
        return out
