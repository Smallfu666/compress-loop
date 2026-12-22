"""Budget P82's projected residual in prefixes of 96 two-bit coefficients."""

import torch


def groups(n, cap=240):
    if not 2 <= n <= 32768 or cap not in (208, 240):
        raise ValueError("invalid prefix length or packet budget")
    m = n - 1
    fixed = 163840 + 138 * m + (m + 3) // 4
    # Short prefixes still decode, but the exact sink can break the 240 B target.
    return min(4 * m, max(m, (cap * n - fixed) // 24))


def pack(pair, n, *, projected, cap=240, budget=None):
    code, table = pair
    budget = groups(n, cap) if budget is None else budget
    m = n - 1
    if not m <= budget <= 4 * m or code.shape != (m, 96) or projected.shape != (m, 384):
        raise ValueError("wrong residual dimensions")
    # Each upgrade removes the current omitted tail. Stable ties preserve prefixes.
    energy = projected.float().view(m, 4, 96)[:, 1:].square().sum(-1)
    tail = energy.flip(1).cumsum(1).flip(1).cpu()
    if not torch.isfinite(tail).all():
        raise ValueError("nonfinite residual energy")
    selected = tail.flatten().argsort(descending=True, stable=True)[:budget - m]
    extra = torch.bincount(selected // 3, minlength=m).byte()
    keep = torch.arange(4) <= extra[:, None]
    levels = torch.zeros((m + 3) // 4, dtype=torch.uint8)
    for i in range(4):
        part = extra[i::4]
        levels[:len(part)] |= part << (2 * i)
    data = code.view(m, 4, 24)[keep]
    assert data.shape == (budget, 24)
    return levels, data, table


def projected_gain(projected, restored):
    if projected.shape != restored.shape or projected.ndim != 2 or projected.shape[1] != 384:
        raise ValueError("wrong projected residual dimensions")
    return (restored * (2 * projected - restored)).view(-1, 4, 96).sum(2)


def marginal(pair, gain, budget, *, max_groups=None):
    code, table = pair
    m = len(code)
    if gain.shape != (m, 4) or code.shape != (m, 96) or not m <= budget <= 4 * m:
        raise ValueError("wrong marginal residual dimensions")
    # Four presence bits instead of a two-bit count. Pay for the larger mask first.
    cost = (m + 1) // 2 - (m + 3) // 4
    limit = (24 * budget - cost) // 24
    if max_groups is not None:
        limit = min(limit, max_groups)
    gain = gain.flatten().cpu()
    if not torch.isfinite(gain).all():
        raise ValueError("nonfinite marginal gain")
    order = gain.argsort(descending=True, stable=True)[:limit]
    keep = torch.zeros(m * 4, dtype=torch.bool)
    keep[order] = gain[order] > 0
    bits = torch.zeros((m + 1) // 2, dtype=torch.uint8)
    for i in range(8):
        bits[:len(keep[i::8])] |= keep[i::8].byte() << i
    return bits, code.reshape(-1, 24)[keep], table


def unpack(wire, n, decode, *, independent=False):
    levels, data, table = wire
    m = n - 1
    count = (m + 1) // 2 if independent else (m + 3) // 4
    if (not 2 <= n <= 32768 or levels.shape != (count,) or levels.dtype != torch.uint8
            or data.dtype != torch.uint8 or table.dtype != torch.float16
            or table.shape != (4, 384) or not torch.isfinite(table).all()):
        raise ValueError("invalid residual packet")
    if independent:
        if m % 2 and levels[-1] > 15:
            raise ValueError("nonzero residual mask padding")
        keep = ((levels[:, None] >> torch.arange(8)) & 1).bool().view(-1, 4)[:m]
    else:
        extra = (levels[:, None] >> torch.arange(0, 8, 2)) & 3
        keep = torch.arange(4) <= extra.flatten()[:m, None]
    if data.shape != (int(keep.sum()), 24):
        raise ValueError("residual payload length mismatch")
    code = torch.zeros(m, 4, 24, dtype=torch.uint8)
    code[keep] = data
    z = decode((code.view(m, 96), table))
    # Index zero can map to a nonzero level, so mask after the table lookup.
    z.view(m, 4, 96).masked_fill_(~keep.to(z.device)[:, :, None], 0)
    return z
