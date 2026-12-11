"""Interleaved rANS over a flat symbol stream, vectorised across S streams.

Every symbol carries its own table id; each step advances all S streams by one symbol, so the Python loop runs
ceil(N/S) times and only touches S elements. States are 32 bit in int64, probabilities have 12 bits, and a symbol
renormalises at most one 16-bit word. Words are kept as int16 bit patterns because torch 2.11 CUDA cannot
advanced-index 16-bit unsigned tensors.
"""
import math

import torch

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


def encode(sym, grp, ngroups, streams=0):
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
    alpha = torch.zeros(ngroups, dtype=torch.int32, device=dev)
    for step in range(steps):
        lo = step * s
        cnt = min(s, n - lo)
        vbuf[:cnt] = sym[lo:lo + cnt]
        gbuf[:cnt] = grp[lo:lo + cnt]
        alpha.scatter_reduce_(0, gbuf[:cnt].long(), vbuf[:cnt].abs(), reduce="amax")
    alpha8 = alpha.clamp(max=127).to(torch.uint8)
    alpha32 = alpha8.to(torch.int32)

    counts = torch.zeros((ngroups, 256), dtype=torch.int64, device=dev)
    flat = counts.reshape(-1)
    ones = torch.ones(s, dtype=torch.int64, device=dev)
    for step in range(steps):
        lo = step * s
        cnt = min(s, n - lo)
        vbuf[:cnt] = sym[lo:lo + cnt]
        gbuf[:cnt] = grp[lo:lo + cnt]
        sy, out, a = _symbols(vbuf[:cnt], gbuf[:cnt], alpha32)
        sy = torch.where(out, 2 * a + 1, sy)
        flat.scatter_add_(0, (gbuf[:cnt] * 256 + sy).long(), ones[:cnt])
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


def decode(obj, grp):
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
