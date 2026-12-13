"""v13: v10 with the slot score measured instead of predicted, and optionally mixed with the row's value energy.

Selection is v10's machinery (sink and tail forced, a global top fraction, one mask per (layer, head)), but the
score it ranks with is chosen by KVH_SEL:

  kvzap  the shipped KVzap-Linear prediction (v10's behaviour, the default);
  attn   the attention the slot actually receives in this very prefill: mean over a uniform query subset of the
         causal softmax weight, summed over the query heads sharing the kv head;
  mix    attn^a * value^b with KVH_SEL_AB="a,b"; value is the row's centred value energy ||v_t - mean_v||^2.
  lastk  r4c: the same causal mass, but averaged over only the last KVH_LASTK queries of the prefill (the tokens
         that sit where the question will be), instead of over all of them;
  lastlogit  r4c: the mean *pre-softmax* logit those last KVH_LASTK queries put on the slot.  Not a softmax
         output, so it is not normalised per query and is free to rank one (layer, head) above another -- the
         cross-head scale that a mass score cannot carry.

Both measured terms come from tensors the prefill already produces, so the score costs no bytes in the archive: at
the same KVH_KEEP the ratio is unchanged and only which rows survive differs.
A kept row loses RoPE, is centered and scaled per head, projected onto the fitted basis, rounded at a uniform step
(a smaller one for the tail) and entropy-coded by an interleaved rANS coder; a coordinate whose fixed spread sits far
below the step is not coded at all, since rounding it to zero is already its cheapest code.

Everything fixed lives in one assets.pt (built by tools/pack_v10.py): the KVzap scorer and the fitted basis as int8
with one scale per column, which is re-orthonormalised after loading, and optional layer-by-kind step multipliers.
Env, frozen to literals in the packed file:
KVH_KEEP, KVH_STEP_K, KVH_STEP_V, KVH_TAILSTEP, KVH_RND, KVH_SHRINK, KVH_ROWNORM, KVH_NORM_K, KVH_NORM_V,
KVH_TIERS, KVH_ASSETS, KVH_LOG.
"""
import json
import math
import os
import zlib

import torch
import torch.nn.functional as F

_PREC = 12
_M = 1 << _PREC
_LOW = 1 << 15  # with 16-bit words the state stays in [_LOW, _LOW << 16), which fits a signed 32-bit int
_THRESH = (_LOW >> _PREC) << 16  # x >= freq * _THRESH emits one word; the decoder pulls exactly when the shifted state < _LOW


def _normalise(counts):
    """[G, K] counts -> [G, K] int32 rows summing to _M, >= 1 wherever a symbol was seen."""
    g, k = counts.shape
    total = counts.sum(1, keepdim=True)
    f = counts * _M // total.clamp(min=1)
    f = torch.where(counts > 0, f.clamp(min=1), torch.zeros_like(f))
    rows = torch.arange(g, device=counts.device)
    f[rows, f.argmax(1)] += (_M - f.sum(1)).clamp(min=0)
    for _ in range(k):
        over = f.sum(1) > _M
        if not bool(over.any()):
            break
        f[rows, f.argmax(1)] -= over.to(f.dtype)
    if not bool((f.sum(1) == _M).all()):
        raise ValueError("frequency normalisation failed")
    return f.to(torch.int32)


def _geometry(alpha, used):
    """Per-group alphabet size, flat table offset and flat slot-table offset (all int32 [G])."""
    size = torch.where(used, 2 * alpha.long() + 2, torch.zeros_like(alpha.long()))
    off = size.cumsum(0) - size
    rank = used.long().cumsum(0) - 1
    soff = torch.where(used, rank * _M, torch.zeros_like(rank))
    return size.to(torch.int32), off.to(torch.int32), soff.to(torch.int32)


def _symbols(v, g, alpha):
    a = alpha[g]
    return torch.clamp(v, -a, a) + a, (v < -a) | (v > a), a


def rans_encode(sym, grp, ngroups, streams=0):
    n = sym.numel()
    if grp.numel() != n:
        raise ValueError("grp must have one id per symbol")
    dev = sym.device
    grp = grp.to(dev)
    s = int(streams)
    if s <= 0:
        s = 1 << int(round(math.log2(max(1, n // 3000)))) if n else 256
        s = min(max(s, 256), 131072)
    if s < 1:
        raise ValueError("streams must be positive")
    steps = (n + s - 1) // s
    vbuf = torch.zeros(s, dtype=torch.int32, device=dev)
    gbuf = torch.zeros(s, dtype=torch.int32, device=dev)
    # The two statistics passes need no stream structure, so they run in large chunks, not one step at a time.
    big = 1 << 23
    alpha = torch.zeros(ngroups, dtype=torch.int32, device=dev)
    for lo in range(0, n, big):
        alpha.scatter_reduce_(0, grp[lo:lo + big].long(), sym[lo:lo + big].to(torch.int32).abs(), reduce="amax")
    alpha8 = alpha.clamp(max=127).to(torch.uint8)
    alpha32 = alpha8.to(torch.int32)

    counts = torch.zeros((ngroups, 256), dtype=torch.int64, device=dev)
    for lo in range(0, n, big):
        g = grp[lo:lo + big].to(torch.int32)
        sy, out, a = _symbols(sym[lo:lo + big].to(torch.int32), g, alpha32)
        sy = torch.where(out, 2 * a + 1, sy)
        counts += torch.bincount((g * 256 + sy).long(), minlength=ngroups * 256).view(ngroups, 256)
    used = counts.sum(1) > 0
    size, off, _ = _geometry(alpha8, used)
    total = int(size.sum())
    freq_full = _normalise(counts)
    tab = torch.empty(total, dtype=torch.int16, device=dev)
    u = used.nonzero().flatten()
    for t in u.tolist():
        nt = int(size[t])
        tab[off[t]:off[t] + nt] = freq_full[t, :nt].to(torch.int16)
    tab32 = tab.to(torch.int32)
    pref = tab32.cumsum(0) - tab32
    rep = torch.repeat_interleave(off[u], size[u].long())
    cum = pref - pref[rep]
    pg = int(u[0]) if u.numel() else 0
    pad_sym = int(freq_full[pg].argmax()) if u.numel() else 0

    x = torch.full((s,), _LOW, dtype=torch.int64, device=dev)
    gbuf.fill_(pg)
    rows = min(steps, max(1, n // s)) if n else 1
    buf = torch.empty((rows, s), dtype=torch.int16, device=dev)
    mask = torch.empty((rows, s), dtype=torch.bool, device=dev)
    parts = []
    esc_parts = []
    for end in range(steps, 0, -rows):
        start = max(0, end - rows)
        m = end - start
        for step in range(end - 1, start - 1, -1):
            lo = step * s
            cnt = min(s, n - lo)
            vbuf[:cnt] = sym[lo:lo + cnt]
            gbuf[:cnt] = grp[lo:lo + cnt]
            gbuf[cnt:] = pg
            sy, out, a = _symbols(vbuf, gbuf, alpha32)
            out[cnt:] = False
            if u.numel():
                esc_parts.append(vbuf[out].to(torch.int16))
            sy = torch.where(out, 2 * a + 1, sy)
            sy[cnt:] = pad_sym
            idx = off[gbuf] + sy
            fq = tab32[idx].to(torch.int64)
            cq = cum[idx].to(torch.int64)
            emit = x >= fq * _THRESH
            buf[step - start] = ((((x & 0xFFFF) + 32768) & 0xFFFF) - 32768).to(torch.int16)
            mask[step - start] = emit
            x = torch.where(emit, x >> 16, x)
            x = (x // fq) * _M + (x % fq) + cq
        parts.append(buf[:m][mask[:m]])
    words = torch.cat(parts[::-1]) if parts else torch.empty(0, dtype=torch.int16, device=dev)
    ev = torch.cat(esc_parts[::-1]) if esc_parts else torch.empty(0, dtype=torch.int16, device=dev)
    return {
        "n": int(n),
        "freq": tab,
        "alpha": alpha8,
        "used": used.to(torch.uint8),
        "states": x.to(torch.int32),
        "words": words,
        "esc": ev,
    }


def rans_decode(obj, grp):
    n = int(obj["n"])
    if grp.numel() != n:
        raise ValueError("grp must match the encoded length")
    freq = obj["freq"]
    dev = freq.device
    grp = grp.to(dev)
    alpha8 = obj["alpha"].to(dev)
    used = obj["used"].to(dev).to(torch.bool)
    words = obj["words"].to(dev)
    ev = obj["esc"].to(dev)
    states = obj["states"].to(dev)
    size, off, soff = _geometry(alpha8, used)
    tab32 = freq.to(torch.int32)
    pref = tab32.cumsum(0) - tab32
    u = used.nonzero().flatten()
    rep = torch.repeat_interleave(off[u], size[u].long())
    cum = pref - pref[rep]
    ids = torch.arange(tab32.numel(), device=dev) - rep
    s2s = torch.repeat_interleave(ids, tab32.long()).to(torch.uint8)
    alpha32 = alpha8.to(torch.int32)
    s = states.numel()
    steps = (n + s - 1) // s
    pg = int(u[0]) if u.numel() else 0
    gbuf = torch.full((s,), pg, dtype=torch.int32, device=dev)
    out = torch.empty(n, dtype=torch.int16, device=dev)
    x = states.to(torch.int64)
    nw = words.numel()
    ne = ev.numel()
    ptr = torch.zeros((), dtype=torch.int64, device=dev)
    eptr = torch.zeros((), dtype=torch.int64, device=dev)
    for step in range(steps):
        lo = step * s
        cnt = min(s, n - lo)
        gbuf[:cnt] = grp[lo:lo + cnt]
        gbuf[cnt:] = pg
        slot = x & (_M - 1)
        slot32 = slot.to(torch.int32)
        a = alpha32[gbuf]
        sy = s2s[soff[gbuf] + slot32].to(torch.int32)
        val = sy - a
        idx = off[gbuf] + sy
        fq = tab32[idx]
        cq = cum[idx]
        x = fq.to(torch.int64) * (x >> _PREC) + slot - cq.to(torch.int64)
        need = x < _LOW
        cs = torch.cumsum(need.to(torch.int64), 0)
        if nw:
            take = (ptr + cs - 1).clamp(min=0, max=nw - 1).to(torch.int32)
            w = words[take].to(torch.int32) & 0xFFFF
            x = torch.where(need, (x << 16) | w.to(torch.int64), x)
        ptr = ptr + cs[-1]
        esc = sy > 2 * a
        esc[cnt:] = False
        if ne:
            ecs = torch.cumsum(esc.to(torch.int64), 0)
            eidx = (eptr + ecs - 1).clamp(min=0, max=ne - 1).to(torch.int32)
            val = torch.where(esc, ev[eidx].to(torch.int32), val)
            eptr = eptr + ecs[-1]
        out[lo:lo + cnt] = val[:cnt].to(torch.int16)
    if int(ptr) != nw or int(eptr) != ne or not bool((x == _LOW).all()):
        raise ValueError("corrupt rANS stream")
    return out


THETA = 1_000_000.0
SINK = 4  # first tokens: v8's 4-bit row quantiser, outside the transform
TAIL = int('128')  # last tokens: always kept, coded with a smaller step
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
        self.keep = float('0.12')
        # Per-layer keep (ds-r1c): one fraction per layer, in layer order, instead of one global fraction.
        keepv = ''
        self.keepv = None
        if keepv not in ("", "off", "0"):
            vals = [float(x) for x in keepv.split(",")]
            if not all(math.isfinite(v) and 0 < v <= 1 for v in vals):
                raise ValueError("KVH_KEEPV needs comma-separated fractions in (0, 1]")
            self.keepv = torch.tensor(vals, dtype=torch.float64)
        self.step = (float('1.6'), float('1.5'))
        self.tailstep = float('0.5')
        tiers = ''
        self.tiers = None
        if tiers not in ("", "off", "0"):
            f, hi, lo = map(float, tiers.split(":"))
            if not (0 < f < 1 and 0 < hi <= lo and math.isfinite(lo)):
                raise ValueError("KVH_TIERS needs f:hi:lo with 0 < f < 1 and finite 0 < hi <= lo")
            self.tiers = f, hi, lo
        self.rnd = float('0.5')
        shrink = '0'
        self.auto_shrink = shrink == "auto"
        self.shrink = 0.0 if self.auto_shrink else float(shrink)
        if not 0 <= self.rnd <= 0.5 or not 0 <= self.shrink < 0.5:
            raise ValueError("v10 requires 0 <= KVH_RND <= 0.5 and 0 <= KVH_SHRINK < 0.5 or auto")
        # Fractions in [0.5, 1) sit on a 2^-24 grid in float32. Round the entry threshold up to that grid.
        self.round_cut = 1 - math.floor(self.rnd * 2**24) / 2**24
        self.rownorm = '0' == "1"
        self.norm = ('row', '0')
        if any(mode not in ("0", "head", "row") for mode in self.norm):
            raise ValueError("KVH_NORM_K and KVH_NORM_V accept 0, head or row")
        self.sel = 'lastlogit'
        if self.sel not in ("kvzap", "attn", "mix", "lastk", "lastlogit"):
            raise ValueError("KVH_SEL accepts kvzap, attn, mix, lastk or lastlogit")
        self.lastk = int('64')
        if self.lastk < 8:
            raise ValueError("KVH_LASTK needs at least 8 queries")
        # r4c gate: on the first compress() of the run, compare the last-k signal against the all-query mass and
        # against KVzap on the same prefill, and write the correlations to out/r4c_probe.json.
        self.probe = '0' == "1"
        self.probe_done = not self.probe
        ab = '1,1'
        self.ab = tuple(float(x) for x in ab.split(","))
        if len(self.ab) != 2 or not all(math.isfinite(x) and x >= 0 for x in self.ab):
            raise ValueError("KVH_SEL_AB needs two finite nonnegative exponents, e.g. 1,1")
        self.attnq = int('1024')
        if self.attnq < 8:
            raise ValueError("KVH_ATTNQ needs at least 8 queries")
        self.log = ''
        if model is not None:
            cfg = model.config
            theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]
            if float(theta) != THETA:
                raise ValueError(f"the transform assumes RoPE theta {THETA}, this model uses {float(theta)}")
        path = ''
        if not path:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
        a = load_assets(path)
        self.w, self.b, self.unit, self.mult = a["w"], a["b"], a["unit"], a["mult"]
        if self.tiers and self.unit != "head":
            raise ValueError("per-head KVH_TIERS requires a head basis")
        self.q, self.scale, self.var = a["q"], a["scale"], a["var"]  # int8 [layers, 2, (heads), dim, dim]
        self._on, self._B, self._V = None, None, None
        if model is not None:
            # The judge does not time __init__, and the first item should not pay for 72 QR factorizations.
            self._dev(next(model.parameters()).device)
        self.seen = {}  # layer -> KVzap scores [kv_heads, n] of the last prefill, dropped by compress()
        self.measured = {}  # layer -> (mass [kv_heads, n], value energy [kv_heads, n]) when KVH_SEL measures
        self.probe_rows = {}  # layer -> (mass_lastk, mass_all, logit_lastk) on the probe prefill only
        self.logit = {}  # layer -> mean pre-softmax logit over the last KVH_LASTK queries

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
        if self.sel in ("attn", "mix"):
            self.measured[int(layer_idx)] = self._measure(queries, keys, values)
        elif self.sel in ("lastk", "lastlogit"):
            mass, logit = self._measure_lastk(queries, keys)
            self.logit[int(layer_idx)] = logit
            self.measured[int(layer_idx)] = (mass, self._energy(values))
            if self.probe:
                self.probe_rows[int(layer_idx)] = (mass, self._measure_all(queries, keys), logit)

    @torch.no_grad()
    def _measure(self, q, k, v):
        """Attention a slot actually receives in this prefill, and its centred value energy.

        q [1, hq, n, d], k and v [1, hk, n, d].  mass[h, t] is the mean over a uniform subset of the prefill's own
        queries of the causal softmax weight on t, summed over the hq/hk query heads of that kv head (so it sums to
        hq/hk per head).  Every query at or before t contributes 0 by the causal mask, so a strided subset is an
        unbiased estimate of the full mean.  energy[h, t] is ||v_t - mean_v||^2 with the mean over the body rows,
        which is the quantity v10 centres and scales away per head.
        """
        hq, hk, n, d = q.shape[1], k.shape[1], k.shape[2], k.shape[3]
        g = hq // hk
        stride = max(1, n // self.attnq)
        qidx = torch.arange(0, n, stride, device=q.device)
        qs = q[0].permute(1, 0, 2)[::stride].float()  # [nq, hq, d]
        kt = k[0].permute(0, 2, 1).float()  # [hk, d, n]
        mass = torch.zeros(hk, n, dtype=torch.float32, device=q.device)
        chunk = max(16, int((64 << 20) / (hk * g * n * 4)))  # keep each logits block near 64 MiB
        for a in range(0, qidx.numel(), chunk):
            qc = qs[a:a + chunk].reshape(-1, hk, g, d).permute(1, 2, 0, 3)
            lg = torch.matmul(qc, kt[:, None]) * (d ** -0.5)
            lg.masked_fill_(torch.arange(n, device=q.device)[None, :] > qidx[a:a + chunk][:, None], float("-inf"))
            mass += lg.softmax(-1).sum(dim=(1, 2))
        mass /= qidx.numel()
        return mass, self._energy(v)

    @torch.no_grad()
    def _energy(self, v):
        """Centred value energy ||v_t - mean_v||^2 per (kv_head, token), the quantity v10 centres and scales away."""
        hk, n = v.shape[1], v.shape[2]
        vv = v[0].float().transpose(0, 1)  # [n, hk, d]
        mu = vv[SINK:].mean(0)
        energy = torch.zeros(hk, n, dtype=torch.float32, device=v.device)
        energy[:, SINK:] = (vv[SINK:] - mu).pow(2).sum(-1).T
        return energy

    def _logits_lastk(self, q, k):
        """Yield (chunk of masked causal logits, its query positions) for the last KVH_LASTK queries."""
        hq, hk, n, d = q.shape[1], k.shape[1], k.shape[2], k.shape[3]
        g = hq // hk
        kk = min(self.lastk, n)
        qidx = torch.arange(n - kk, n, device=q.device)
        qs = q[0].permute(1, 0, 2)[-kk:].float()  # [kk, hq, d]
        kt = k[0].permute(0, 2, 1).float()  # [hk, d, n]
        chunk = max(16, int((64 << 20) / (hk * g * n * 4)))
        for a in range(0, kk, chunk):
            qc = qs[a:a + chunk].reshape(-1, hk, g, d).permute(1, 2, 0, 3)
            lg = torch.matmul(qc, kt[:, None]) * (d ** -0.5)
            qi = qidx[a:a + chunk][:, None]
            lg.masked_fill_(torch.arange(n, device=q.device)[None, :] > qi, float("-inf"))
            yield lg, qidx[a:a + chunk]

    @torch.no_grad()
    def _measure_lastk(self, q, k):
        """Mean causal softmax mass over the last KVH_LASTK queries, and the mean pre-softmax logit over them.

        The prefill sees the context only (the question arrives afterwards), so the last context tokens are the
        queries that sit nearest where the question will be.  mass sums to hq/hk per (head, query) like any softmax
        output and is therefore an equaliser across heads; the logit average is not normalised and carries each
        head's own scale.
        """
        hk, n = k.shape[1], k.shape[2]
        kk = min(self.lastk, n)
        mass = torch.zeros(hk, n, dtype=torch.float32, device=q.device)
        logit = torch.zeros(hk, n, dtype=torch.float32, device=q.device)
        for lg, _ in self._logits_lastk(q, k):
            mass += lg.softmax(-1).sum(dim=(1, 2))
            logit += torch.where(lg == float("-inf"), 0.0, lg).sum(dim=(1, 2))
        return mass / kk, logit / kk

    @torch.no_grad()
    def _measure_all(self, q, k):
        """The all-query mass r3a measured (KVH_ATTNQ strided queries), on the same prefill as _measure_lastk."""
        hk, n, d = k.shape[1], k.shape[2], k.shape[3]
        g = q.shape[1] // hk
        stride = max(1, n // self.attnq)
        qidx = torch.arange(0, n, stride, device=q.device)
        qs = q[0].permute(1, 0, 2)[::stride].float()
        kt = k[0].permute(0, 2, 1).float()
        mass = torch.zeros(hk, n, dtype=torch.float32, device=q.device)
        chunk = max(16, int((64 << 20) / (hk * g * n * 4)))
        for a in range(0, qidx.numel(), chunk):
            qc = qs[a:a + chunk].reshape(-1, hk, g, d).permute(1, 2, 0, 3)
            lg = torch.matmul(qc, kt[:, None]) * (d ** -0.5)
            lg.masked_fill_(torch.arange(n, device=q.device)[None, :] > qidx[a:a + chunk][:, None], float("-inf"))
            mass += lg.softmax(-1).sum(dim=(1, 2))
        return mass / qidx.numel()

    def _scores(self, kv):
        n, Hn = kv[0][0].shape[2], kv[0][0].shape[1]
        if not self.seen:
            raise RuntimeError("v10 takes its scores from observe_prefill; the judge calls it during prefill and "
                               "compress() clears it, so compress() without a fresh prefill has nothing to score")
        S = torch.empty(len(kv), Hn, n, device=kv[0][0].device)
        for li in range(len(kv)):
            if self.sel != "kvzap":
                got = self.measured.get(li)
                if got is None:
                    raise RuntimeError(f"observe_prefill never measured layer {li}, which compress() has to rank")
                mass, energy = got
                if tuple(mass.shape) != (Hn, n) or tuple(energy.shape) != (Hn, n):
                    raise RuntimeError(f"layer {li}: measured {tuple(mass.shape)} slots but the cache has {(Hn, n)}")
                a, b = self.ab
                if self.sel == "lastlogit":
                    S[li] = self.logit[li]
                    continue
                # log domain: both factors span decades, and only their ratio matters to a top-k.
                S[li] = (a * torch.log(mass + 1e-9) if a else 0) + (b * torch.log(energy + 1e-12) if b else 0)
                continue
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
        if self.keepv is not None:
            if self.keepv.numel() != L:
                raise ValueError(f"KVH_KEEPV holds {self.keepv.numel()} fractions for {L} layers")
            nvec = H if self.unit == "head" else 1
            shape = (L, H, nbody) if self.unit == "head" else (L, nbody)
            out = torch.zeros(shape, dtype=torch.bool, device=dev)
            for l in range(L):
                f = body[l].reshape(-1) if self.unit == "head" else body[l].amax(0)
                ml = min(f.numel(), max(int(round(float(self.keepv[l]) * f.numel())), nvec * ntail))
                out[l].reshape(-1)[f.argsort(descending=True)[:ml]] = True
            return out
        # head: one budget for the whole model, so heads and layers compete and the forced tail keeps each alive.
        # layer: one budget for (layer, token), the score being the strongest head's, so a whole layer keeps a token.
        flat = body.reshape(-1) if self.unit == "head" else body.amax(1).reshape(-1)
        total = flat.numel()
        m = min(total, max(int(round(self.keep * total)), (L * H if self.unit == "head" else L) * ntail))
        keep = torch.zeros(total, dtype=torch.bool, device=dev)
        keep[flat.argsort(descending=True)[:m]] = True
        return keep.view(L, H, nbody) if self.unit == "head" else keep.view(L, nbody)

    @torch.no_grad()
    def _probe_dump(self, kv, scores, nsink, nbody):
        """r4c gate: is the last-k signal a different signal, and does it agree with KVzap where mass does not?

        Runs once, on the first compress() of the run, from the same prefill the arm selects on.  Spearman is taken
        two ways: globally over every body slot of every (layer, head) -- the pool a global top-k actually ranks --
        and per (layer, head), whose median is the within-cell agreement.  The top-12% Jaccard says whether the
        selected rows differ at all.
        """
        self.probe_done = True
        L, H = len(kv), kv[0][0].shape[1]
        n = kv[0][0].shape[2]
        if len(self.probe_rows) != L:  # only a last-k arm measures the two extra signals
            return
        body = slice(nsink, nbody)
        lastk, allm, logit, kvz = [], [], [], []
        for li in range(L):
            m, a, lg = self.probe_rows[li]
            lastk.append(m[:, body]); allm.append(a[:, body])
            logit.append(lg[:, body]); kvz.append(self.seen[li][:, body])
        lastk, allm, logit, kvz = (torch.stack(x) for x in (lastk, allm, logit, kvz))

        def rho(x, y):
            x, y = x.double().flatten(), y.double().flatten()
            rx, ry = x.argsort().argsort().double(), y.argsort().argsort().double()
            rx -= rx.mean(); ry -= ry.mean()
            den = rx.pow(2).sum().sqrt() * ry.pow(2).sum().sqrt()
            return float((rx * ry).sum() / den) if den > 0 else float("nan")

        def rho_cell(x, y):
            v = [rho(x[l, h], y[l, h]) for l in range(L) for h in range(H)]
            t = torch.tensor(v, dtype=torch.float64)
            t = t[torch.isfinite(t)]
            return float(t.median()) if t.numel() else float("nan")

        def jac(x, y, f=0.12):
            k = max(1, int(round(f * x.numel())))
            ix = torch.zeros(x.numel(), dtype=torch.bool); ix[x.flatten().argsort(descending=True)[:k]] = True
            iy = torch.zeros(y.numel(), dtype=torch.bool); iy[y.flatten().argsort(descending=True)[:k]] = True
            return float((ix & iy).sum()) / float((ix | iy).sum())

        out = {"n": n, "body_slots": int((nbody - nsink) * L * H), "lastk": self.lastk,
               "attnq": self.attnq, "sel": self.sel,
               "global": {"lastk_vs_all": rho(lastk, allm), "lastk_vs_kvzap": rho(lastk, kvz),
                          "all_vs_kvzap": rho(allm, kvz), "logit_vs_kvzap": rho(logit, kvz),
                          "logit_vs_all": rho(logit, allm)},
               "per_cell_median": {"lastk_vs_all": rho_cell(lastk, allm), "lastk_vs_kvzap": rho_cell(lastk, kvz),
                                   "all_vs_kvzap": rho_cell(allm, kvz), "logit_vs_kvzap": rho_cell(logit, kvz)},
               "top12pct_jaccard": {"lastk_vs_all": jac(lastk, allm), "lastk_vs_kvzap": jac(lastk, kvz),
                                    "all_vs_kvzap": jac(allm, kvz), "logit_vs_kvzap": jac(logit, kvz)}}
        print("R4C_PROBE " + json.dumps(out), flush=True)
        try:
            os.makedirs("out", exist_ok=True)
            with open(os.path.join("out", "r4c_probe.json"), "w") as f:
                json.dump(out, f, indent=1)
        except OSError as e:  # a read-only cwd must not kill the arm that is being measured
            print(f"r4c probe: could not write out/r4c_probe.json: {e}", flush=True)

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

    def _apply_tiers(self, layout, var, steps, hi, lo, *, scores=None, fraction=None, packed=None):
        # One shared K/V bit per kept body row, in layer, head, position order.
        writing = packed is None
        if writing:
            parts = []
        else:
            bits = unpack_mask(packed, 1, packed.numel() * 8).flatten()
        offset = 0
        for l, recs in enumerate(layout):
            rec = recs[0]
            high = torch.zeros_like(rec["body"])
            for h, (a, m, _) in enumerate(rec["spans"]):
                count = m - a
                if not count:
                    continue
                if writing:
                    kept = scores[l, h, rec["rows"][a:m]]
                    take = math.floor(fraction * count + 0.5)
                    rank = kept.argsort(descending=True, stable=True)
                    high[a + rank[:take]] = True
                    parts.append(high[a:m])
                else:
                    high[a:m] = bits[offset:offset + count]
                offset += count
            for j, rec in enumerate(recs):
                step = steps[j] * (self.mult[l][j] if self.mult is not None else 1.)
                cb, gb, ch, gh = self._groups(var[l, j], step * lo, step * hi, 25 * j)
                rec.update(cb=cb, gb=gb, ch=ch, gh=gh, high=high)
                rec["stepr"][rec["body"]] = step * lo
                rec["stepr"][high] = step * hi
        if writing:
            flags = torch.cat(parts) if parts else var.new_empty(0, dtype=torch.bool)
            return pack_mask(flags.view(1, -1))
        if packed.numel() != (offset + 7) // 8:
            raise ValueError("wrong tier bitmap size")

    def _code_mask(self, rec):
        """One (layer, K/V) block's coded-column mask."""
        nrow, dev = rec["head"].numel(), rec["head"].device
        cmask = torch.empty((nrow, rec["cb"].shape[1]), dtype=torch.bool, device=dev)
        for h, (a, m, b) in enumerate(rec["spans"]):
            if "high" in rec:
                cmask[a:m] = torch.where(rec["high"][a:m, None], rec["ch"][h], rec["cb"][h])
            else:
                cmask[a:m] = rec["cb"][h]
            cmask[m:b] = rec["ct"][h]
        return cmask

    def _grps(self, rec, cmask=None):
        """The group id of every symbol, in the order the column mask flattens the block (head -> row -> column)."""
        if "high" in rec:
            if cmask is None:
                cmask = self._code_mask(rec)
            groups = torch.empty_like(cmask, dtype=torch.uint8)
            for h, (a, m, b) in enumerate(rec["spans"]):
                groups[a:m] = torch.where(rec["high"][a:m, None], rec["gh"][h], rec["gb"][h])
                groups[m:b] = rec["gt"][h]
            return groups[cmask]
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

    def _raw_rows(self, coeff, rec, basis, mu, scale, g):
        if self.unit == "layer":
            x = coeff @ basis.T
            if g is not None:
                x = x * g[:, None]
            return x.view(len(x), *mu.shape) * scale[None, :, None] + mu
        raw = torch.empty_like(coeff)
        for h, (a, _, b) in enumerate(rec["spans"]):
            if b > a:
                x = coeff[a:b] @ basis[h].T
                if g is not None:
                    x = x * g[a:b, None]
                raw[a:b] = x * scale[h] + mu[h]
        return raw[:, None, :]

    def _norm_reference(self, rec, mu, scale):
        # The existing fp16 header supplies a typical physical norm for each head.
        ref = (mu.square().sum(-1) + mu.shape[-1] * scale.square()).sqrt()
        return ref[rec["head"][rec["body"]]][:, None] if self.unit == "head" else ref

    @staticmethod
    def _relative_norm(code):
        return torch.exp2(code.float() / 16).masked_fill(code == -128, 0)

    def _row_gain(self, rms_code, norm_code, body):
        g = torch.exp2(rms_code.float() / 8)
        if norm_code is None:
            return g
        # The norm byte also sets the quantizer scale on these body rows.
        scale = g.new_empty(body.shape)
        scale[~body] = g
        scale[body] = self._relative_norm(norm_code).square().mean(-1).sqrt().clamp_min(2**-8)
        return scale

    def _head_gain(self, original, decoded, rec):
        def energy(x):
            if self.unit == "layer":
                return x[:rec["spans"][0][1]].square().sum((0, 2))
            return torch.stack([x[a:m].square().sum() for a, m, _ in rec["spans"]])

        den = energy(decoded)
        return torch.where(den > 0, (energy(original) / den).sqrt(), 1.).clamp_max(65504).half()

    def _restore_norm(self, raw, rec, data, reference):
        if data.dtype == torch.float16:
            gain = data.float()
            if self.unit == "head":
                for h, (a, m, _) in enumerate(rec["spans"]):
                    raw[a:m].mul_(gain[h])
            else:
                raw[:rec["spans"][0][1]].mul_(gain[:, None])
            return
        rows = raw[rec["body"]]
        length = rows.norm(dim=-1)
        target = self._relative_norm(data) * reference
        gain = target / length.masked_fill(length == 0, 1)
        raw[rec["body"]] = rows * gain[..., None]
        return (length == 0).sum()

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
            if self.tiers or self.mult is not None or self.rnd != 0.5 or self.auto_shrink or self.shrink or self.norm != ("0", "0"):
                # Use exactly the base steps the decoder reads.
                steps, tstep = self._read_steps(header)
                if min(*steps, *tstep) <= 0:
                    raise ValueError("v10 needs positive steps at the header's 1e-4 precision")
            scores = self._scores(kv)
            if not self.probe_done:
                self._probe_dump(kv, scores, nsink, nbody)
            mask = self._select(scores, nsink, nbody, ntail)
            layout = self._layout(mask, ntail, steps, tstep, H, var)
            if self.tiers:
                f, hi, lo = self.tiers
                tier_bits = self._apply_tiers(layout, var, steps, hi, lo, scores=scores[:, :, nsink:], fraction=f)
            del scores
            columns = torch.zeros_like(var, dtype=torch.bool) if self.rnd != 0.5 and nbody > ntail else None
            fitted = torch.zeros((L, 2), dtype=torch.float16, device=dev) if self.auto_shrink and nbody > ntail else None
            hm = hadamard(d).to(dev)
            cos, sin = rope_cos_sin(n, d, dev)
            mus, ss, sk, sv, rn, syms, grps = [], [], [], [], [], [], []
            norm_parts = [[], []]
            zero_rows = torch.zeros(2, dtype=torch.long, device=dev) if self.log else None
            checked_rows = [0, 0]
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
                    mode = self.norm[j]
                    if mode != "0" and not any(m > a for a, m, _ in rec["spans"]):
                        mode = "0"
                    norm_data = reference = None
                    if mode != "0":
                        pos = nsink + rec["rows"]
                        original = raw[j][pos, rec["head"]][:, None] if self.unit == "head" else raw[j][pos]
                        if mode == "row":
                            reference = self._norm_reference(rec, ml[j].float(), sl[j].float())
                            length = original[rec["body"]].norm(dim=-1)
                            code = (16 * (length / reference).log2()).round().clamp(-127, 127)
                            norm_data = code.masked_fill(length == 0, -128).to(torch.int8)
                    xr, g = x0, None
                    if self.rownorm:
                        rms_rows = x0 if norm_data is None else x0[~rec["body"]]
                        code = (8 * rms_rows.pow(2).mean(1).sqrt().clamp_min(1e-6).log2()).round().clamp(-128, 127)
                        code = code.to(torch.int8)
                        g = self._row_gain(code, norm_data, rec["body"])
                        xr = x0 / g[:, None]
                        rn.append(code)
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
                        if "ch" in rec:
                            rec["ch"] &= live
                            live = rec["cb"] | rec["ch"]
                        else:
                            live = rec["cb"]
                        columns[l, j] = live.view_as(columns[l, j])
                    cmask = self._code_mask(rec)
                    syms.append(q[cmask].to(torch.int16))
                    grps.append(self._grps(rec, cmask))
                    shrink = self.shrink or None
                    if fitted is not None:
                        use = cmask & rec["body"][:, None] & (q != 0)
                        residual = (q.abs() - scaled.abs()).masked_fill_(~use, 0)
                        d_fit = residual.sum() / use.sum().clamp_min(1)
                        # Largest fp16 below 0.5. Both processes use the stored value.
                        fitted[l, j] = d_fit.clamp(0, 0.499755859375)
                        shrink = fitted[l, j].float()
                    if mode == "head" or (mode == "row" and self.log):
                        coeff = self._reconstruct(q.masked_fill(~cmask, 0), rec, shrink)
                        decoded = self._raw_rows(coeff, rec, B[l, j], ml[j].float(), sl[j].float(), g)
                        if mode == "head":
                            norm_data = self._head_gain(original, decoded, rec)
                        if self.log:
                            zeros = self._restore_norm(decoded, rec, norm_data, reference)
                            if mode == "row":
                                zero_rows[j] += zeros
                                checked_rows[j] += norm_data.numel()
                            err[j] += (decoded - original).square().sum(dtype=torch.float64)
                            den[j] += original.square().sum(dtype=torch.float64)
                    elif self.log:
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
                    if norm_data is not None:
                        norm_parts[j].append(norm_data.flatten())
            sym = torch.cat(syms) if syms else torch.zeros(0, dtype=torch.int16, device=dev)
            grp = torch.cat(grps) if grps else torch.zeros(0, dtype=torch.uint8, device=dev)
            rows = L * H if self.unit == "head" else L
            obj = dict(rans=rans_encode(sym, grp, NGRP) if sym.numel() else None,
                       mask=pack_mask(mask.reshape(rows, nbody)), unit=int(self.unit == "layer"),
                       layers=L, heads=H, dim=d, n=n, nsink=nsink, ntail=ntail,
                       mu=torch.stack(mus), s=torch.stack(ss), sink=dict(k=sk, v=sv),
                       rn=torch.cat(rn) if rn else None,
                       steps=header)
            if self.tiers:
                obj["tiers"] = (hi, lo, tier_bits)
            if columns is not None:
                obj["columns"] = pack_mask(columns.reshape(-1, dv))
            if fitted is not None or self.shrink:
                obj["shrink"] = fitted if fitted is not None else self.shrink
            if any(norm_parts):
                obj["norm"] = tuple(torch.cat(parts) if parts else None for parts in norm_parts)
            if self.log:
                rel = (err / den.clamp_min(1e-12)).tolist()
                stats = {}
                if self.norm != ("0", "0"):
                    stats = dict(norm_bytes=_nbytes(obj.get("norm")), norm_zero_kv=zero_rows.tolist(),
                                 norm_checked_kv=checked_rows)
                stats.update(n=n, kept=float(mask.float().mean()) if mask.numel() else 0.0,
                             rans=_nbytes(obj["rans"]), mask=_nbytes(obj["mask"]),
                             ms=_nbytes(obj["mu"]) + _nbytes(obj["s"]), sink=_nbytes(obj["sink"]),
                             rn=_nbytes(obj["rn"]), other=_nbytes(obj.get("columns")) + _nbytes(fitted)
                             + _nbytes(obj.get("tiers")), rel_k=rel[0], rel_v=rel[1])
                with open(self.log, "a") as f:
                    f.write(json.dumps(stats) + "\n")
            return obj
        finally:
            self.seen.clear()
            self.measured.clear()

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
        if "tiers" in c:
            hi, lo, packed = c["tiers"]
            self._apply_tiers(layout, var, steps, hi, lo, packed=packed)
        columns = unpack_mask(c["columns"], var.numel() // dv, dv).view_as(var) if "columns" in c else None
        shrink = c.get("shrink")
        grps, at = [], 0
        for l in range(L):
            for j in (0, 1):
                rec = layout[l][j]
                if columns is not None:
                    rec["cb"] &= columns[l, j].view_as(rec["cb"])
                    if "ch" in rec:
                        rec["ch"] &= columns[l, j].view_as(rec["ch"])
                cmask = self._code_mask(rec)
                grp = self._grps(rec, cmask)
                rec.update(cmask=cmask, at=at, nsym=grp.numel())
                grps.append(grp)
                at += rec["nsym"]
        sym = rans_decode(c["rans"], torch.cat(grps)).to(dev) if at else \
            torch.zeros(0, dtype=torch.int16, device=dev)
        cos, sin = rope_cos_sin(n, d, dev)
        hm = hadamard(d).to(dev)
        rn_at = 0
        norm = c.get("norm", (None, None))
        norm_at = [0, 0]
        report_zeros = not self.log and any(t is not None and t.dtype == torch.int8 for t in norm)
        zero_rows = torch.zeros(2, dtype=torch.long, device=dev) if report_zeros else None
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
                mu, s = c["mu"][l, j].float(), c["s"][l, j].float()
                norm_data = row_codes = reference = g = None
                rms_count = nrow
                if norm[j] is not None:
                    nbody_rows = sum(m - a for a, m, _ in rec["spans"])
                    if nbody_rows:
                        per_row = 1 if self.unit == "head" else H
                        row_mode = norm[j].dtype == torch.int8
                        count = nbody_rows * per_row if row_mode else H
                        norm_data = norm[j][norm_at[j]:norm_at[j] + count]
                        norm_at[j] += count
                        if row_mode:
                            norm_data = row_codes = norm_data.view(nbody_rows, per_row)
                            reference = self._norm_reference(rec, mu, s)
                            rms_count -= nbody_rows
                if c["rn"] is not None:
                    g = self._row_gain(c["rn"][rn_at:rn_at + rms_count].to(dev), row_codes, rec["body"])
                    rn_at += rms_count
                raw = self._raw_rows(y, rec, B[l, j], mu, s, g)
                if norm_data is not None:
                    zeros = self._restore_norm(raw, rec, norm_data, reference)
                    if report_zeros and row_codes is not None:
                        zero_rows[j] += zeros
                if self.unit == "head":
                    for h, (a, m, b) in enumerate(rec["spans"]):
                        if b > a:
                            block = raw[a:b, 0]
                            if j == 0:
                                pos = nsink + rec["rows"][a:b]
                                block = rope(block, cos[pos, 0], sin[pos, 0])
                            (K if j == 0 else V)[h, nsink:nsink + b - a] = block
                else:
                    if j == 0:
                        pos = nsink + rec["rows"]
                        raw = rope(raw, cos[pos], sin[pos])
                    (K if j == 0 else V)[:, nsink:nsink + nrow] = raw.permute(1, 0, 2)
            Rl = layout[l][0]["Rl"]
            cnt = torch.full((H,), nsink + Rl[0], dtype=torch.long, device=dev) if self.unit == "layer" \
                else nsink + torch.tensor(Rl, dtype=torch.long, device=dev)
            mask_out = torch.arange(n, device=dev)[None, :] < cnt[:, None]
            out.append((K[None].bfloat16(), V[None].bfloat16(), mask_out[None]))
        if report_zeros:
            checked = [t.numel() if t is not None and t.dtype == torch.int8 else 0 for t in norm]
            print(f"v10 norm_zero_kv={zero_rows.tolist()} norm_checked_kv={checked}")
        return out
