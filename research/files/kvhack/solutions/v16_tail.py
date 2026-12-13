"""v16_tail: v10 with the forced tail length as a knob (KVH_TAIL), 128 by default.

This file is solutions/v10.py plus one setting: the number of last body tokens forced into the budget.  With
KVH_TAIL unset, or set to 128, every byte it writes and every tensor it returns is identical to v10's.  An explicit
KVH_TAIL must be strictly smaller than the body (`n - SINK`), because a tail that covers the body forces every slot;
the default path keeps v10's `min(TAIL, nbody)`.  Selection,
quantisation, the codec, RoPE, rANS and the sink path are untouched, and KVH_TAILSTEP keeps its v10 meaning (a step
multiplier for the tail rows, not a count).

v10: KVzap picks the slots, one fixed orthogonal transform per layer, one step per row class, rANS.

Selection is v8's (a KVzap-Linear score per (head, token) slot, sink and tail forced, a global top fraction).
A kept row loses RoPE, is centered and scaled per head, projected onto the fitted basis, rounded at a uniform step
(a smaller one for the tail) and entropy-coded by an interleaved rANS coder; a coordinate whose fixed spread sits far
below the step is not coded at all, since rounding it to zero is already its cheapest code.

Everything fixed lives in one assets.pt (built by tools/pack_v10.py): the KVzap scorer and the fitted basis as int8
with one scale per column, which is re-orthonormalised after loading, and optional layer-by-kind step multipliers.
Env, frozen to literals in the packed file:
KVH_KEEP, KVH_STEP_K, KVH_STEP_V, KVH_TAILSTEP, KVH_TAIL, KVH_RND, KVH_SHRINK, KVH_ROWNORM, KVH_ASSETS, KVH_LOG.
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

THETA = 1_000_000.0
SINK = 4  # first tokens: v8's 4-bit row quantiser, outside the transform
TAIL = 128  # last tokens: always kept, coded with a smaller step; KVH_TAIL overrides the count, not the step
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
    mult = a.get("mult")
    if mult is not None:
        if mult.shape != (w.shape[0], 2) or not (mult.isfinite() & (mult > 0)).all():
            raise ValueError(f"{path}: mult must hold one finite positive K and V multiplier per layer")
        mult = mult.tolist() if (mult != 1).any() else None
    return dict(w=w, b=b, q=q, scale=scale.float(), var=var.float(), unit=unit, mult=mult)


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
        self.step = (float(os.environ.get("KVH_STEP_K", "0.5")), float(os.environ.get("KVH_STEP_V", "0.7")))
        self.tailstep = float(os.environ.get("KVH_TAILSTEP", "0.5"))
        self.tail, self.tail_set = self._tail_len()
        self.rnd = float(os.environ.get("KVH_RND", "0.5"))
        shrink = os.environ.get("KVH_SHRINK", "0")
        self.auto_shrink = shrink == "auto"
        self.shrink = 0.0 if self.auto_shrink else float(shrink)
        if not 0 <= self.rnd <= 0.5 or not 0 <= self.shrink < 0.5:
            raise ValueError("v10 requires 0 <= KVH_RND <= 0.5 and 0 <= KVH_SHRINK < 0.5 or auto")
        # Fractions in [0.5, 1) sit on a 2^-24 grid in float32. Round the entry threshold up to that grid.
        self.round_cut = 1 - math.floor(self.rnd * 2**24) / 2**24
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
        self.w, self.b, self.unit, self.mult = a["w"], a["b"], a["unit"], a["mult"]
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

    @staticmethod
    def _tail_len():
        """(forced tail length, whether KVH_TAIL set it).  Unset or empty keeps v10's TAIL."""
        raw = os.environ.get("KVH_TAIL", "")
        if raw == "":
            return TAIL, False
        try:
            tail = int(raw, 10)
        except ValueError:
            raise ValueError(f"KVH_TAIL must be a whole number of tokens >= 0, got {raw!r}") from None
        if tail < 0:
            raise ValueError(f"KVH_TAIL must be a whole number of tokens >= 0, got {raw!r}")
        return tail, True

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
                factor = self.mult[l][j] if self.mult is not None else 1.0
                step, tail = steps[j] * factor, tstep[j] * factor
                cb, gb, ct, gt = self._groups(var[l, j].view(nvec, -1), step, tail, 25 if j else 0)
                stepr = torch.where(body, torch.tensor(step, device=dev), torch.tensor(tail, device=dev))
                recs.append(dict(rows=rows, head=head, body=body, Rl=Rl, spans=spans, cb=cb, ct=ct,
                                 gb=gb, gt=gt, stepr=stepr))
            out.append(recs)
        return out

    def _code_mask(self, rec):
        """One (layer, K/V) block's coded-column mask."""
        nrow, dev = rec["head"].numel(), rec["head"].device
        cmask = torch.empty((nrow, rec["cb"].shape[1]), dtype=torch.bool, device=dev)
        for h, (a, m, b) in enumerate(rec["spans"]):
            cmask[a:m] = rec["cb"][h]  # a broadcast row, not a gather: a head's rows are contiguous
            cmask[m:b] = rec["ct"][h]
        return cmask

    def _grps(self, rec):
        """The group id of every symbol, in the order the column mask flattens the block (head -> row -> column)."""
        cb, ct = rec["cb"], rec["ct"]
        ncb, nct = torch.stack([cb.sum(-1), ct.sum(-1)]).tolist()
        gb, gt = rec["gb"][cb].split(ncb), rec["gt"][ct].split(nct)
        parts = []
        for h, (a, m, b) in enumerate(rec["spans"]):
            parts += [gb[h].repeat(m - a), gt[h].repeat(b - m)]
        return torch.cat(parts)

    def _groups(self, var, step, tstep, base):
        # The fixed spread cutoff drops low-variance coordinates. Actual samples can exceed the fitted spread.
        # Every op is elementwise in float64, so taking a layer's heads together keeps each value's bits.
        v = var.double().clamp_min(1e-24).sqrt()
        b = (2 * (v / step).log2()).round().long()
        t = (2 * (v / tstep).log2()).round().long()
        cb, ct = b >= BIN_LO, t >= BIN_LO
        gb = (b.clamp(BIN_LO, BIN_HI) + 4 + base).to(torch.uint8)
        gt = (t.clamp(BIN_LO, BIN_HI) + 4 + base).to(torch.uint8)
        return cb, gb, ct, gt

    def _quantize(self, scaled, body):
        q = scaled.round()
        if self.rnd != 0.5:
            magnitude = scaled.abs()
            whole = magnitude.floor()
            deadzone = (whole + (magnitude - whole >= self.round_cut)).copysign(scaled)
            q = torch.where(body[:, None], deadzone, q)
        return q.clamp_(-32767, 32767)

    @staticmethod
    def _reconstruct(q, rec, shrink):
        if shrink is not None:
            q = q - q.sign() * (rec["body"][:, None] * shrink)
        return q * rec["stepr"][:, None]

    @staticmethod
    def _read_steps(header):
        k, v, tail = header.float().tolist()
        steps = (k / 1e4, v / 1e4)
        return steps, tuple(x * tail / 1e4 for x in steps)

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n, dev = kv[0][0].shape[2], kv[0][0].device
        L, H, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[3]
        self._check(L, H, d)
        B, var = self._dev(dev)
        # A layer unit is the same code with one vector per layer: the heads' dims laid end to end.
        dv = H * d if self.unit == "layer" else d
        nsink, nbody = min(SINK, n), max(n - SINK, 0)
        ntail = min(self.tail, nbody)
        steps, tstep = self.step, (self.step[0] * self.tailstep, self.step[1] * self.tailstep)
        try:
            if self.tail_set and nbody and self.tail >= nbody:
                # An explicit tail that covers the whole body leaves no selected row and would silently keep every
                # slot.  The unset default is v10's min(TAIL, nbody), which a short cache may legitimately saturate.
                raise ValueError(f"KVH_TAIL={self.tail} is not smaller than this cache's {nbody} body tokens; an "
                                 "explicit tail that covers the whole body forces every slot, so leave KVH_TAIL "
                                 "unset for v10's min(TAIL, nbody)")
            header = torch.tensor([round(x * 1e4) for x in (*steps, self.tailstep)], dtype=torch.int64)
            if self.mult is not None or self.rnd != 0.5 or self.auto_shrink or self.shrink:
                # Use exactly the base steps the decoder reads.
                steps, tstep = self._read_steps(header)
                if min(*steps, *tstep) <= 0:
                    raise ValueError("v10 needs positive steps at the header's 1e-4 precision")
            mask = self._select(self._scores(kv), nsink, nbody, ntail)
            if nbody and not mask.any():
                # KVH_TAIL=0 removes the floor that keeps the last tokens; a budget rounded to 0 then writes a cache
                # of sinks only.  Refuse instead of returning one silently.
                raise ValueError("v16_tail refuses a budget that keeps no body row: with KVH_TAIL=0 the last-token floor "
                                 "is gone, so KVH_KEEP has to round to at least one slot")
            layout = self._layout(mask, ntail, steps, tstep, H, var)
            columns = torch.zeros_like(var, dtype=torch.bool) if self.rnd != 0.5 and nbody > ntail else None
            fitted = torch.zeros((L, 2), dtype=torch.float16, device=dev) if self.auto_shrink and nbody > ntail else None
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
                    y = torch.empty(nrow, dv, device=dev)
                    for h, (a, m, b) in enumerate(rec["spans"]):
                        if b > a:
                            y[a:b] = xr[a:b] @ (B[l, j, h] if self.unit == "head" else B[l, j])
                    scaled = y / rec["stepr"][:, None]
                    q = self._quantize(scaled, rec["body"])
                    if columns is not None:
                        live = torch.stack([q[a:m].ne(0).any(0) for a, m, _ in rec["spans"]])
                        rec["cb"] &= live
                        columns[l, j] = rec["cb"].view_as(columns[l, j])
                    cmask = self._code_mask(rec)
                    syms.append(q[cmask].to(torch.int16))
                    grps.append(self._grps(rec))
                    shrink = self.shrink or None
                    if fitted is not None:
                        use = cmask & rec["body"][:, None] & (q != 0)
                        residual = (q.abs() - scaled.abs()).masked_fill_(~use, 0)
                        d_fit = residual.sum() / use.sum().clamp_min(1)
                        # Largest fp16 below 0.5. Both processes use the stored value.
                        fitted[l, j] = d_fit.clamp(0, 0.499755859375)
                        shrink = fitted[l, j].float()
                    if self.log:
                        e = (self._reconstruct(q.masked_fill(~cmask, 0), rec, shrink) - y).pow(2)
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
                       steps=header)
            if columns is not None:
                obj["columns"] = pack_mask(columns.reshape(-1, dv))
            if fitted is not None or self.shrink:
                obj["shrink"] = fitted if fitted is not None else self.shrink
            if self.log:
                rel = (err / den.clamp_min(1e-12)).tolist()
                with open(self.log, "a") as f:
                    f.write(json.dumps(dict(
                        n=n, kept=float(mask.float().mean()) if mask.numel() else 0.0,
                        rans=_nbytes(obj["rans"]), mask=_nbytes(obj["mask"]),
                        ms=_nbytes(obj["mu"]) + _nbytes(obj["s"]), sink=_nbytes(obj["sink"]),
                        rn=_nbytes(obj["rn"]), other=_nbytes(obj.get("columns")) + _nbytes(fitted),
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
        steps, tstep = self._read_steps(c["steps"])
        nrows = L * H if self.unit == "head" else L
        mask = unpack_mask(c["mask"], nrows, nbody)
        mask = mask.view(L, H, nbody) if self.unit == "head" else mask.view(L, nbody)
        layout = self._layout(mask, ntail, steps, tstep, H, var)
        columns = unpack_mask(c["columns"], var.numel() // dv, dv).view_as(var) if "columns" in c else None
        shrink = c.get("shrink")
        grps, at = [], 0
        for l in range(L):
            for j in (0, 1):
                rec = layout[l][j]
                if columns is not None:
                    rec["cb"] &= columns[l, j].view_as(rec["cb"])
                cmask = self._code_mask(rec)
                grp = self._grps(rec)
                rec.update(cmask=cmask, at=at, nsym=grp.numel())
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
                    d_fit = shrink[l, j].float() if isinstance(shrink, torch.Tensor) else shrink
                    y = self._reconstruct(y, rec, d_fit)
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
