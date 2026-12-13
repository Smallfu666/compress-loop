"""v10: KVzap picks the slots, one fixed orthogonal transform per layer, one step per row class, rANS.

Selection is v8's (a KVzap-Linear score per (head, token) slot, sink and tail forced, a global top fraction).
A kept row loses RoPE, is centered and scaled per head, projected onto the fitted basis, rounded at a uniform step
(a smaller one for the tail) and entropy-coded by an interleaved rANS coder; a coordinate whose fixed spread sits far
below the step is not coded at all, since rounding it to zero is already its cheapest code.

Everything fixed lives in one assets.pt (built by tools/pack_v10.py): the KVzap scorer and the fitted basis as int8
with one scale per column, which is re-orthonormalised after loading.  Env, frozen to literals in the packed file:
KVH_KEEP, KVH_STEP_K, KVH_STEP_V, KVH_TAILSTEP, KVH_ROWNORM, KVH_ASSETS, KVH_LOG.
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
        """Per layer, the blocks in coding order: layer -> K then V -> head -> rows -> columns."""
        unit = "layer" if mask.dim() == 2 else "head"
        out = []
        for l in range(mask.shape[0]):
            if unit == "head":
                per_h = [mask[l, h].nonzero().squeeze(1) for h in range(H)]
            else:
                per_h = [mask[l].nonzero().squeeze(1)]
            recs = []
            for j in (0, 1):
                for h in (range(H) if unit == "head" else (None,)):
                    v = var[l, j] if h is None else var[l, j, h]
                    cb, gb, ct, gt = self._groups(v, steps[j], tstep[j], 25 if j else 0)
                    recs.append((j, h, per_h[h if h is not None else 0], cb, gb, ct, gt))
            out.append(recs)
        return out

    def _groups(self, var, step, tstep, base):
        # bin = half-octaves between a coordinate's fixed spread and the step; below BIN_LO rounding is always zero.
        v = var.double().clamp_min(1e-24).sqrt()
        b = (2 * (v / step).log2()).round().long()
        t = (2 * (v / tstep).log2()).round().long()
        cb, ct = b >= BIN_LO, t >= BIN_LO
        gb = (b.clamp(BIN_LO, BIN_HI) + 4 + base)[cb].to(torch.uint8)
        gt = (t.clamp(BIN_LO, BIN_HI) + 4 + base)[ct].to(torch.uint8)
        return cb, gb, ct, gt

    @torch.no_grad()
    def compress(self, kv, queries, info):
        n, dev = kv[0][0].shape[2], kv[0][0].device
        L, H, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[3]
        self._check(L, H, d)
        B, var = self._dev(dev)
        nsink, nbody = min(SINK, n), max(n - SINK, 0)
        ntail = min(TAIL, nbody)
        steps, tstep = self.step, (self.step[0] * self.tailstep, self.step[1] * self.tailstep)
        try:
            mask = self._select(self._scores(kv), nsink, nbody, ntail)
            layout = self._layout(mask, ntail, steps, tstep, H, var)
            hm = hadamard(d).to(dev)
            cos, sin = rope_cos_sin(n, d, dev)
            mus, ss, sk, sv, rn, syms, grps = [], [], [], [], [], [], []
            err, den = [0.0, 0.0], [0.0, 0.0]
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
                for (j, h, tokens, cb, gb, ct, gt) in layout[l]:
                    R = tokens.numel()
                    if R == 0:
                        continue
                    x0 = xs[j][tokens][:, h] if h is not None else xs[j][tokens].reshape(R, -1)
                    xr, g = x0, None
                    if self.rownorm:
                        # One code per row: the step is absolute, so a row's own scale has to be stored with it.
                        code = (8 * x0.pow(2).mean(1).sqrt().clamp_min(1e-6).log2()).round().clamp(-128, 127)
                        g = torch.exp2(code.to(torch.int8).float() / 8)
                        xr = x0 / g[:, None]
                        rn.append(code.to(torch.int8))
                    y = xr @ (B[l, j, h] if h is not None else B[l, j])
                    stepr = torch.full((R,), steps[j], device=dev)
                    if ntail:
                        stepr[R - ntail:] = tstep[j]
                    q = (y / stepr[:, None]).round().clamp(-32767, 32767)
                    Rb = R - ntail  # the tail tokens are the last kept rows, so the split keeps rows ascending
                    syms.append(q[:Rb][:, cb].to(torch.int16).reshape(-1))
                    grps.append(gb.repeat(Rb))
                    syms.append(q[Rb:][:, ct].to(torch.int16).reshape(-1))
                    grps.append(gt.repeat(ntail))
                    if self.log:
                        e = (q * stepr[:, None] - y).pow(2)
                        if g is not None:
                            e = e * g[:, None].pow(2)
                        s_f, mu_f = sl[j].float(), ml[j].float()
                        if h is not None:
                            err[j] += float(e.sum()) * float(s_f[h]) ** 2
                            den[j] += float((x0 * s_f[h] + mu_f[h]).pow(2).sum())
                        else:
                            err[j] += float((e * (s_f ** 2).repeat_interleave(d)).sum())
                            den[j] += float((x0.view(R, H, d) * s_f[None, :, None] + mu_f[None]).pow(2).sum())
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
                with open(self.log, "a") as f:
                    f.write(json.dumps(dict(
                        n=n, kept=float(mask.float().mean()) if mask.numel() else 0.0,
                        rans=_nbytes(obj["rans"]), mask=_nbytes(obj["mask"]),
                        ms=_nbytes(obj["mu"]) + _nbytes(obj["s"]), sink=_nbytes(obj["sink"]),
                        rn=_nbytes(obj["rn"]), other=0,
                        rel_k=err[0] / max(den[0], 1e-12), rel_v=err[1] / max(den[1], 1e-12))) + "\n")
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
        st = c["steps"].float()
        steps = (float(st[0]) / 1e4, float(st[1]) / 1e4)
        tstep = tuple(x * float(st[2]) / 1e4 for x in steps)
        rows = L * H if self.unit == "head" else L
        mask = unpack_mask(c["mask"], rows, nbody)
        mask = mask.view(L, H, nbody) if self.unit == "head" else mask.view(L, nbody)
        layout = self._layout(mask, ntail, steps, tstep, H, var)
        grps, recs, at, rn_at = [], [], 0, 0
        for l in range(L):
            for (j, h, tokens, cb, gb, ct, gt) in layout[l]:
                R = tokens.numel()
                Rb = R - ntail
                nb, nt = Rb * int(cb.sum()), ntail * int(ct.sum())
                grps += [gb.repeat(Rb), gt.repeat(ntail)]
                recs.append((l, j, h, tokens, R, Rb, cb, ct, at, nb, nt, rn_at))
                at, rn_at = at + nb + nt, rn_at + R
        sym = tcoder.decode(c["rans"], torch.cat(grps)).to(dev) if at else \
            torch.zeros(0, dtype=torch.int16, device=dev)
        cos, sin = rope_cos_sin(n, d, dev)
        hm = hadamard(d).to(dev)
        out = []
        for l in range(L):
            K = torch.zeros(H, n, d, device=dev)
            V = torch.zeros(H, n, d, device=dev)
            if nsink:
                K[:, :nsink] = (sink_dequant(c["sink"]["k"][l], d, dev) @ hm.T).view(nsink, H, d).permute(1, 0, 2)
                V[:, :nsink] = (sink_dequant(c["sink"]["v"][l], d, dev) @ hm.T).view(nsink, H, d).permute(1, 0, 2)
            cnt = torch.full((H,), nsink, dtype=torch.long, device=dev)
            for (l2, j, h, tokens, R, Rb, cb, ct, at, nb, nt, r0) in recs:
                if l2 != l:
                    continue
                y = torch.zeros(R, d if h is not None else H * d, device=dev)
                if nb:
                    y[:Rb, cb] = sym[at:at + nb].float().view(Rb, -1) * steps[j]
                if nt:
                    y[Rb:, ct] = sym[at + nb:at + nb + nt].float().view(ntail, -1) * tstep[j]
                x = y @ (B[l, j, h] if h is not None else B[l, j]).T
                if c["rn"] is not None:
                    x = x * torch.exp2(c["rn"][r0:r0 + R].to(dev).float() / 8)[:, None]
                mu, s = c["mu"][l, j].float(), c["s"][l, j].float()
                if h is not None:
                    raw = x * s[h] + mu[h]
                    if j == 0:
                        raw = rope(raw, cos[nsink + tokens, 0], sin[nsink + tokens, 0])
                    (K if j == 0 else V)[h, nsink:nsink + R] = raw
                    cnt[h] = nsink + R
                else:
                    raw = x.view(R, H, d) * s[None, :, None] + mu[None]
                    if j == 0:
                        raw = rope(raw, cos[nsink + tokens], sin[nsink + tokens])
                    (K if j == 0 else V)[:, nsink:nsink + R] = raw.permute(1, 0, 2)
                    if j == 0:
                        cnt[:] = nsink + R
            mask_out = torch.arange(n, device=dev)[None, :] < cnt[:, None]
            out.append((K[None].bfloat16(), V[None].bfloat16(), mask_out[None]))
        return out
