"""Interleaved rANS for a quantised coefficient matrix, vectorised over S streams.

Every step advances all streams by one symbol, so the Python loop runs ceil(n*r/S) times. A stream is one rANS
coder: state in int64 (32-bit range), at most one 16-bit word renormalised per symbol, 12-bit probabilities.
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


def _slot_table(freq):
    """[G, K] frequencies summing to _M -> [G, _M] symbol per slot."""
    g, k = freq.shape
    sym = torch.arange(k, device=freq.device).repeat(g)
    return torch.repeat_interleave(sym, freq.reshape(-1)).to(torch.uint8).reshape(g, _M)


def encode(q, group, streams=0):
    n, r = q.shape
    dev = q.device
    total = n * r
    g = group.to(device=dev, dtype=torch.int64)
    if g.numel() != r:
        raise ValueError("group must have one entry per column")
    ng = int(g.max()) + 1 if r else 1
    qf = q.reshape(-1)
    a = min(max(int(qf.max()), -int(qf.min())), 127) if total else 0
    esc = 2 * a + 1
    nal = 2 * a + 2
    outside = (qf < -a) | (qf > a)
    ev = qf[outside].to(torch.int16)
    sym = (qf.clamp(-a, a) + a).to(torch.uint8)
    sym[outside] = esc

    counts = torch.zeros((ng, nal), dtype=torch.int64, device=dev)
    s2 = sym.reshape(n, r)
    for t in range(ng):
        cols = (g == t).nonzero(as_tuple=True)[0]
        if cols.numel():
            counts[t] = torch.bincount(s2.index_select(1, cols).reshape(-1), minlength=nal)
    f = _normalise(counts)
    cum = f.cumsum(1) - f

    s = int(streams)
    if s <= 0:
        s = 1 << int(round(math.log2(max(1, total // 1500)))) if total else 256
        s = min(max(s, 256), 65536)
    if s < 1:
        raise ValueError("streams must be positive")
    k = (total + s - 1) // s

    j0 = torch.arange(s, device=dev) % r if r else torch.zeros(s, dtype=torch.int64, device=dev)
    pad = f.argmax(1)[g] if r else torch.zeros(0, dtype=torch.int32, device=dev)
    syms = torch.empty(k * s, dtype=torch.uint8, device=dev)
    syms[:total] = sym
    if k * s > total:
        p = torch.arange(total, k * s, device=dev)
        syms[total:] = pad[p % r]
    ff = f.reshape(-1)
    cc = cum.reshape(-1)
    x = torch.full((s,), _LOW, dtype=torch.int64, device=dev)
    parts = []
    for step in range(k - 1, -1, -1):
        j = j0 + (step * s) % r
        j = torch.where(j >= r, j - r, j)
        gt = g[j]
        idx = gt * nal + syms[step * s:(step + 1) * s].long()
        fq = ff[idx].to(torch.int64)
        cq = cc[idx].to(torch.int64)
        emit = x >= fq * _THRESH
        parts.append((x & 0xFFFF).to(torch.uint16)[emit])
        x = torch.where(emit, x >> 16, x)
        x = (x // fq) * _M + (x % fq) + cq
    # encoder emits step k-1 first; the decoder consumes step 0 first, so reverse the per-step chunks
    words = torch.cat(parts[::-1]) if parts else torch.zeros(0, dtype=torch.uint16, device=dev)

    if ng <= 256:
        gs = g.to(torch.uint8)
    elif ng <= 32768:
        gs = g.to(torch.int16)
    else:
        gs = g.to(torch.int32)
    return {
        "n": int(n),
        "r": int(r),
        "freq": f.to(torch.int16),
        "group": gs,
        "states": x.to(torch.int32),
        "words": words,
        "esc": ev,
    }


def decode(obj):
    n = int(obj["n"])
    r = int(obj["r"])
    freq = obj["freq"]
    dev = freq.device
    g = obj["group"].to(device=dev, dtype=torch.int64)
    ev = obj["esc"].to(device=dev, dtype=torch.int16)
    words = obj["words"].to(device=dev)
    x = obj["states"].to(device=dev, dtype=torch.int64)
    ng, nal = freq.shape
    f = freq.to(torch.int32)
    cum = f.cumsum(1) - f
    s2s = _slot_table(f)
    s = x.numel()
    total = n * r
    k = (total + s - 1) // s
    j0 = torch.arange(s, device=dev) % r if r else torch.zeros(s, dtype=torch.int64, device=dev)
    ff = f.reshape(-1)
    cc = cum.reshape(-1)
    ss = s2s.reshape(-1)
    nw = words.numel()
    syms = torch.empty(k * s, dtype=torch.uint8, device=dev)
    ptr = torch.zeros((), dtype=torch.int64, device=dev)
    for step in range(k):
        j = j0 + (step * s) % r
        j = torch.where(j >= r, j - r, j)
        gt = g[j]
        slot = x & (_M - 1)
        sy = ss[gt * _M + slot]
        syms[step * s:(step + 1) * s] = sy
        idx = gt * nal + sy.long()
        fq = ff[idx].to(torch.int64)
        cq = cc[idx].to(torch.int64)
        x = fq * (x >> _PREC) + slot - cq
        need = x < _LOW
        cs = torch.cumsum(need.to(torch.int64), 0)
        take = (ptr + cs - 1).clamp(min=0, max=nw - 1) if nw else cs
        x = torch.where(need, (x << 16) | words[take].to(torch.int64), x) if nw else x
        ptr = ptr + cs[-1]
    if int(ptr) != nw or not bool((x == _LOW).all()):
        raise ValueError("corrupt rANS stream")
    sym = syms[:total]
    out = sym.to(torch.int16) - (nal // 2 - 1)
    esc = nal - 1
    m = sym == esc
    if bool(m.any()):
        out[m] = ev
    return out.reshape(n, r)
