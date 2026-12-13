"""v14: v10 plus a tiny 4-bit residual patch on the coded body rows that reconstruct worst.

v10 is unchanged: KVzap picks the slots, one fixed orthogonal transform per layer, one step per row class, rANS,
and a coordinate whose fixed spread sits far below the step is not coded. v14 adds one optional second stage. After
v10's rounding, the encoder knows `yhat` (what the decoder will rebuild) and so the residual `r = y - yhat`. It scores
every coded body row by `sum(r^2)` in actual K/V units (the row's rownorm factor g and its head scale s included),
keeps at most `round(KVH_PATCH_FRAC * 2 * L * H * nbody)` of them and only those above
`KVH_PATCH_MEDIAN * median(candidate scores)`, then stores that row's full dv residual as 4-bit codes with one fp16
maxabs/7 scale. Sinks and tail rows are never patched. The decoder adds the dequantised residual in the y domain,
before the inverse basis, mu/s and RoPE, so nothing else about v10's reconstruction changes.

`KVH_PATCH_FRAC=0` (the default) returns exactly v10's object and reconstruction. A patch is one dict:
`idx` int32 [rows] flat `(layer * 2 + kind) * 2**20 + coded-row`, strictly ascending and unique;
`q` uint8 [(rows * dv + 1) // 2] two nibbles per byte, code + 8 (1..15); `scale` fp16 [rows].
The layer unit is rejected when patching is on. Env, frozen to literals in the packed file:
KVH_KEEP, KVH_STEP_K, KVH_STEP_V, KVH_TAILSTEP, KVH_RND, KVH_SHRINK, KVH_ROWNORM, KVH_ASSETS, KVH_LOG,
KVH_PATCH_FRAC, KVH_PATCH_MEDIAN.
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
TAIL = 128  # last tokens: always kept, coded with a smaller step
NGRP = 50  # 25 groups per vector kind: clamp(bin, -4, 20) + 4, plus 25 for V
BIN_LO, BIN_HI = -4, 20
LM4 = (0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326)
PATCH_ROW_BASE = 1 << 20  # flat patch index = (layer * 2 + kind) * PATCH_ROW_BASE + row inside that block
PATCH_LEVELS = 7  # 4-bit symmetric residual: codes -7..7, stored as code + 8 so zero is nibble 8
PATCH_CHUNK = 2048  # rows per chunk in the patch encoder; bounds every [rows, dv] temporary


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


def patch_dequant(packed, scale, rows, dv, device):
    """[rows, dv] float32 residual from the stored bytes and fp16 scales: the only path either process uses."""
    if rows == 0:
        return torch.zeros(0, dv, device=device)
    q = _unpack4(packed, rows * dv, device).view(rows, dv).to(torch.int32) - 8
    return q.float() * scale.to(device=device).float()[:, None]


def _next_half(t):
    """One representable fp16 step up (0 -> the smallest subnormal); scales here are finite and nonnegative."""
    bits = t.contiguous().view(torch.int16).to(torch.int32) + 1
    return bits.to(torch.int16).view(torch.float16)


def patch_quant(r, dv):
    """4-bit symmetric residual quantiser: one fp16 maxabs/7 scale per row, two codes per byte.

    The fp16 scale is chosen so that `7 * scale >= maxabs` in float32. Round-to-nearest fp16 can land below
    maxabs/7 (and underflow to zero), which used to make the largest code clamp to 7 and break the rounding bound;
    one ulp up restores coverage, so every nonzero residual stays inside [-7, 7] and its error is at most scale/2.
    Rows are processed in chunks (an even number of nibbles each) so the encoder's temporaries stay bounded.

    Returns (packed, scale, again), where `again` is patch_dequant of the returned bytes. The encoder rebuilds its
    own patch through the stored fp16 scale, so the two processes add bit-identical values.
    """
    rows, dev = r.shape[0], r.device
    if r.dim() != 2 or r.shape[1] != dv:
        raise ValueError(f"patch residual is {tuple(r.shape)}, expected [{rows}, {dv}]")
    if not torch.isfinite(r).all():
        raise ValueError("patch residual must be finite")
    if rows == 0:
        return (torch.zeros(0, dtype=torch.uint8, device=dev), torch.zeros(0, dtype=torch.float16, device=dev),
                torch.zeros(0, dv, device=dev))
    packed = torch.empty((rows * dv + 1) // 2, dtype=torch.uint8, device=dev)
    scale = torch.empty(rows, dtype=torch.float16, device=dev)
    again = torch.empty_like(r)
    step = PATCH_CHUNK if dv % 2 == 0 else PATCH_CHUNK + PATCH_CHUNK % 2  # each chunk packs whole bytes
    nib = 0
    for a in range(0, rows, step):
        rc = r[a:a + step]
        k = rc.shape[0]
        maxabs = rc.abs().amax(1)
        if bool((maxabs > PATCH_LEVELS * 65504.0).any()):
            raise ValueError("patch residual is too large for an fp16 scale")
        sc = (maxabs / PATCH_LEVELS).half()
        sf = sc.float()
        for _ in range(2):  # one ulp up is enough after round-to-nearest; the second only guards subnormals
            need = (maxabs > 0) & (sf * PATCH_LEVELS < maxabs)
            if not bool(need.any()):
                break
            sc = torch.where(need, _next_half(sc), sc)
            sf = sc.float()
        q = torch.zeros_like(rc)
        live = sf > 0
        if bool(live.any()):
            q[live] = (rc[live] / sf[live, None]).round().clamp_(-PATCH_LEVELS, PATCH_LEVELS)
        start, nib = nib // 2, nib + k * dv
        end = (nib + 1) // 2
        packed[start:end] = _pack4((q.to(torch.int8) + 8).to(torch.uint8))
        scale[a:a + k] = sc
        back = patch_dequant(packed[start:end], sc, k, dv, dev)
        again[a:a + k] = back
        # scale/2 plus the relative error of one float32 division; no absolute fudge is needed any more.
        bound = sf[:, None] * (0.5 + 1e-6)
        if not bool(((back - rc).abs() <= bound).all()):
            raise ValueError("4-bit patch residual exceeded its rounding bound")
    return packed, scale, again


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
        self.patch_frac = float(os.environ.get("KVH_PATCH_FRAC", "0"))
        if not 0.0 <= self.patch_frac <= 1.0:
            raise ValueError("v14 requires 0 <= KVH_PATCH_FRAC <= 1")
        self.patch_median = 12.0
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
        if self.patch_frac:
            if self.unit != "head":
                raise ValueError("v14 patches head-unit rows only; build the assets with --unit head")
            self.patch_median = float(os.environ.get("KVH_PATCH_MEDIAN", "12"))
            if not math.isfinite(self.patch_median) or self.patch_median <= 0:
                raise ValueError("v14 requires a finite positive KVH_PATCH_MEDIAN")
        self._patch_stats = None
        self._on, self._B, self._V = None, None, None
        if model is not None:
            # The judge does not time __init__, and the first item should not pay for 72 QR factorizations.
            self._dev(next(model.parameters()).device)
        self.seen = {}  # layer -> scores [kv_heads, n] of the last prefill, dropped by compress()

    def _build_patch(self, kv, layout, every, counts, sym_at, sym, cap, dv, dev, B, cos, sin,
                     mu32, s32, fitted, nsink):
        """Median gate over every candidate, one global top-cap, then only those rows' residuals.

        Pass 1 keeps scores only, so no residual pool is ever held. A selected row's yhat is rebuilt from the same
        symbol stream the decoder will decode (`sym`), and its y is recomputed for that row alone, so the stored
        residual is exactly what the decoder has to add. All big temporaries are per-chunk.
        """
        if every.numel() == 0 or cap <= 0:
            return None
        median = torch.median(every)
        top = torch.topk(every, min(cap, int(every.numel())), largest=True, sorted=False)
        keep = top.values > self.patch_median * median
        if not bool(keep.any()):
            return None
        gidx = top.indices[keep]
        rows = int(gidx.numel())
        counts_t = torch.tensor(counts, dtype=torch.int64, device=dev)
        offs = torch.cumsum(counts_t, 0) - counts_t
        blk = torch.searchsorted(offs, gidx, right=True) - 1
        local = gidx - offs[blk]
        res = torch.empty(rows, dv, device=dev)
        idx = torch.empty(rows, dtype=torch.int64, device=dev)
        fill = 0
        for b in blk.unique().tolist():
            l, j = divmod(int(b), 2)
            rec = layout[l][j]
            rows_c = (rec["body"] & self._code_mask(rec).any(1)).nonzero().squeeze(1)
            if rows_c.numel() != counts[int(b)]:
                raise AssertionError(f"block {b}: {rows_c.numel()} candidates but {counts[int(b)]} scores")
            sel = rows_c[local[blk == b]]
            sel = sel[torch.argsort(sel)]
            got = self._patch_rows(kv, rec, l, j, sel, dv, B, cos, sin, sym, sym_at[int(b)],
                                   mu32[l][j], s32[l][j], fitted, nsink)
            res[fill:fill + sel.numel()] = got
            idx[fill:fill + sel.numel()] = int(b) * PATCH_ROW_BASE + sel
            fill += sel.numel()
        if fill != rows:
            raise AssertionError(f"filled {fill} patch rows, expected {rows}")
        order = torch.argsort(idx)
        idx, res = idx[order], res[order]
        packed, scale, again = patch_quant(res, dv)
        err = den = 0.0
        for a in range(0, rows, PATCH_CHUNK):
            diff = (again[a:a + PATCH_CHUNK] - res[a:a + PATCH_CHUNK]).double()
            err += float(diff.pow(2).sum())
            den += float(res[a:a + PATCH_CHUNK].double().pow(2).sum())
        self._patch_stats = dict(rows=rows, cap=int(cap), candidates=int(every.numel()),
                                 median=float(median), residual_rel=err / max(den, 1e-30))
        return dict(idx=idx.to(torch.int32), q=packed, scale=scale)

    def _patch_rows(self, kv, rec, l, j, sel, dv, B, cos, sin, sym, sym_at, mu, s, fitted, nsink):
        """y and yhat for the selected coded rows of one block, in row chunks."""
        cmask = self._code_mask(rec)
        prefix = torch.cat([cmask.new_zeros(1), cmask.sum(1).to(torch.int64).cumsum(0)])
        shrink = fitted[l, j].float() if fitted is not None else (self.shrink or None)
        heads_n = rec["cb"].shape[0]
        out = torch.empty(sel.numel(), dv, device=sel.device)
        for a in range(0, sel.numel(), PATCH_CHUNK):
            rows = sel[a:a + PATCH_CHUNK]
            k = rows.numel()
            # The decoder's yhat, from exactly the symbols it will decode: no second GEMM has to agree with the first.
            cm = cmask[rows]
            lens = prefix[rows + 1] - prefix[rows]
            starts = sym_at + prefix[rows]
            nnz = int(lens.sum())
            q = torch.zeros(k, dv, device=rows.device)
            if nnz:
                rep = torch.repeat_interleave(starts, lens)
                within = torch.arange(nnz, device=rows.device) \
                    - torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens)
                q[cm] = sym[rep + within].float()
            yhat = self._reconstruct(q, dict(body=rec["body"][rows], stepr=rec["stepr"][rows]), shrink)
            tok = nsink + rec["rows"][rows]
            if j == 0:
                raw = rope(kv[l][0][0][:, tok, :].float().transpose(0, 1), cos[tok], sin[tok], inverse=True)
            else:
                raw = kv[l][1][0][:, tok, :].float().transpose(0, 1)
            heads = rec["head"][rows]
            x0 = ((raw - mu) / s[None, :, None])[torch.arange(k, device=rows.device), heads]  # [k, d]
            xr, g = x0, None
            if self.rownorm:
                code = (8 * x0.pow(2).mean(1).sqrt().clamp_min(1e-6).log2()).round().clamp(-128, 127)
                g = torch.exp2(code.to(torch.int8).float() / 8)
                xr = x0 / g[:, None]
            y = torch.empty(k, dv, device=rows.device)
            for h in range(heads_n):
                m = heads == h
                if bool(m.any()):
                    y[m] = xr[m] @ B[l, j, h]
            out[a:a + k] = y - yhat
        return out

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
        ntail = min(TAIL, nbody)
        steps, tstep = self.step, (self.step[0] * self.tailstep, self.step[1] * self.tailstep)
        try:
            header = torch.tensor([round(x * 1e4) for x in (*steps, self.tailstep)], dtype=torch.int64)
            if self.mult is not None or self.rnd != 0.5 or self.auto_shrink or self.shrink:
                # Use exactly the base steps the decoder reads.
                steps, tstep = self._read_steps(header)
                if min(*steps, *tstep) <= 0:
                    raise ValueError("v10 needs positive steps at the header's 1e-4 precision")
            mask = self._select(self._scores(kv), nsink, nbody, ntail)
            layout = self._layout(mask, ntail, steps, tstep, H, var)
            columns = torch.zeros_like(var, dtype=torch.bool) if self.rnd != 0.5 and nbody > ntail else None
            fitted = torch.zeros((L, 2), dtype=torch.float16, device=dev) if self.auto_shrink and nbody > ntail else None
            hm = hadamard(d).to(dev)
            cos, sin = rope_cos_sin(n, d, dev)
            mus, ss, sk, sv, rn, syms, grps = [], [], [], [], [], [], []
            err = torch.zeros(2, dtype=torch.float64, device=dev) if self.log else None
            den = torch.zeros(2, dtype=torch.float64, device=dev) if self.log else None
            # The cap counts original non-sink slots, not kept rows: keep fraction must not change the patch budget.
            cap = int(round(self.patch_frac * 2 * L * H * nbody)) if self.patch_frac > 0 and nbody > 0 else 0
            patch_on = cap > 0
            # One preallocated score per possible coded body slot; no residual is kept in pass 1.
            scores = torch.empty(2 * L * H * nbody, dtype=torch.float32, device=dev) if patch_on else None
            counts, sym_at = [], []
            at_score = at_sym = 0
            mu32 = [[None, None] for _ in range(L)] if patch_on else None
            s32 = [[None, None] for _ in range(L)] if patch_on else None
            self._patch_stats = None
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
                    if patch_on:
                        mu32[l][j], s32[l][j] = mu, s
                    ml.append(mu.half())
                    sl.append(s.half())
                mus.append(torch.stack(ml))
                ss.append(torch.stack(sl))
                for j in (0, 1):
                    rec = layout[l][j]
                    nrow = rec["rows"].numel()
                    if nrow == 0:
                        if patch_on:
                            counts.append(0)
                            sym_at.append(at_sym)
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
                    if patch_on:
                        sym_at.append(at_sym)
                        at_sym += int(cmask.sum())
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
                    yhat = self._reconstruct(q.masked_fill(~cmask, 0), rec, shrink) \
                        if (patch_on or self.log) else None
                    if patch_on:
                        r = y - yhat
                        if not torch.isfinite(r).all():
                            raise ValueError(f"layer {l} kind {j}: non-finite reconstruction residual")
                        # Only coded body rows compete; sinks are outside the transform and the tail has its own step.
                        cand = rec["body"] & cmask.any(1)
                        k = 0
                        if cand.any():
                            rows_c = cand.nonzero().squeeze(1)
                            # Actual K/V units: the row leaves the transform as x * g * s (+ mu, a shift).
                            scale2 = sl[j].float()[rec["head"][rows_c]].pow(2)
                            if g is not None:
                                scale2 = scale2 * g[rows_c].pow(2)
                            score_c = r[rows_c].pow(2).sum(1, dtype=torch.float64) * scale2.double()
                            k = int(rows_c.numel())
                            scores[at_score:at_score + k] = score_c.to(torch.float32)
                            at_score += k
                        counts.append(k)
                    if self.log:
                        e = (yhat - y).pow(2)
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
            patch = None
            if patch_on:
                if at_sym != int(sym.numel()):
                    raise AssertionError(f"symbol offsets cover {at_sym} symbols, the stream holds {int(sym.numel())}")
                patch = self._build_patch(kv, layout, scores[:at_score], counts, sym_at, sym, cap, dv, dev,
                                          B, cos, sin, mu32, s32, fitted, nsink)
                del scores, mu32, s32  # the score buffer and the fp32 mu/s are not needed past the patch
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
            if patch is not None:
                obj["patch"] = patch
            if self.log:
                rel = (err / den.clamp_min(1e-12)).tolist()
                entry = dict(
                    n=n, kept=float(mask.float().mean()) if mask.numel() else 0.0,
                    rans=_nbytes(obj["rans"]), mask=_nbytes(obj["mask"]),
                    ms=_nbytes(obj["mu"]) + _nbytes(obj["s"]), sink=_nbytes(obj["sink"]),
                    rn=_nbytes(obj["rn"]), other=_nbytes(obj.get("columns")) + _nbytes(fitted),
                    rel_k=rel[0], rel_v=rel[1])
                if patch_on:
                    stats = self._patch_stats or {}
                    entry.update(patch_rows=stats.get("rows", 0), patch_cap=cap,
                                 patch_bytes=_nbytes(obj.get("patch")),
                                 patch_residual_rel=stats.get("residual_rel"))
                with open(self.log, "a") as f:
                    f.write(json.dumps(entry) + "\n")
            return obj
        finally:
            self.seen.clear()

    def _read_patch(self, c, layout, L, H, n, dv, dev):
        """Validate the stored patch and return {block: (coded rows, dequantised residual)}.

        Every failure raises: ignoring a corrupt patch would silently change the reconstruction the encoder measured.
        The flat index is `(layer * 2 + kind) * PATCH_ROW_BASE + row`, so a row is checked against the same layout
        the encoder used, and sinks, tail rows and uncoded rows are refused.
        """
        p = c.get("patch")
        if p is None:
            return None
        if not self.patch_frac:
            raise ValueError("the object carries a patch but KVH_PATCH_FRAC is 0; encoder and decoder configs differ")
        if not isinstance(p, dict) or set(p) != {"idx", "q", "scale"}:
            raise ValueError("patch must be a dict with exactly the keys idx, q and scale")
        idx, q, scale = p["idx"], p["q"], p["scale"]
        for name, t, dtype in (("idx", idx, torch.int32), ("q", q, torch.uint8),
                               ("scale", scale, torch.float16)):
            if not isinstance(t, torch.Tensor) or t.dtype != dtype or t.dim() != 1:
                raise ValueError(f"patch {name} must be a 1-D {dtype} tensor")
        rows = int(idx.numel())
        if rows == 0 or int(scale.numel()) != rows:
            raise ValueError(f"patch holds {rows} indices and {int(scale.numel())} scales")
        if int(q.numel()) != (rows * dv + 1) // 2:
            raise ValueError(f"patch q holds {int(q.numel())} bytes, {rows} rows of {dv} need {(rows * dv + 1) // 2}")
        if int(_unpack4(q, rows * dv, dev).min()) < 1:
            raise ValueError("patch q holds nibble 0, outside the stored code+8 range 1..15")
        if (rows * dv) % 2 and int(q[-1]) >> 4:
            raise ValueError("patch q's final high nibble is padding and must be zero")
        if not torch.isfinite(scale).all() or bool((scale < 0).any()):
            raise ValueError("patch scale must be finite and nonnegative")
        nbody = n - c["nsink"]
        cap = int(round(self.patch_frac * 2 * L * H * nbody))
        if rows > cap:
            raise ValueError(f"patch holds {rows} rows, more than the {cap} the cap allows")
        if bool((idx < 0).any()) or (rows > 1 and not bool((idx[1:] > idx[:-1]).all())):
            raise ValueError("patch idx must be nonnegative, strictly ascending and unique")
        blk = (idx // PATCH_ROW_BASE).to(torch.int64)
        row = (idx % PATCH_ROW_BASE).to(torch.int64)
        if int(blk.max()) >= 2 * L:
            raise ValueError(f"patch idx names block {int(blk.max())}, the object has {2 * L}")
        # idx is strictly ascending, so each block's rows are one contiguous segment: no per-block copy.
        bounds = [0] + [int(x) for x in (torch.nonzero(blk[1:] != blk[:-1]).squeeze(1) + 1).tolist()] + [rows]
        groups = {}
        for a, b in zip(bounds[:-1], bounds[1:]):
            code = int(blk[a])
            l, j = divmod(code, 2)
            rec = layout[l][j]
            sel = row[a:b]
            if int(sel.max()) >= rec["rows"].numel():
                raise ValueError(f"patch idx row {int(sel.max())} is outside block ({l}, {j})'s "
                                 f"{rec['rows'].numel()} coded rows")
            if not bool((rec["body"] & rec["cmask"].any(1))[sel].all()):
                raise ValueError(f"patch idx points at a sink, tail or uncoded row in block ({l}, {j})")
            groups[code] = (sel, a, b)
        residual = patch_dequant(q, scale, rows, dv, dev)
        return {code: (sel, residual[a:b]) for code, (sel, a, b) in groups.items()}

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
        patch = self._read_patch(c, layout, L, H, n, dv, dev)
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
                if patch is not None:
                    pr = patch.get(l * 2 + j)
                    if pr is not None:
                        # y domain: before the inverse basis, mu/s and RoPE, exactly where the encoder measured it.
                        y[pr[0]] += pr[1]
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
