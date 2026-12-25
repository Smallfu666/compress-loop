"""Budget P82's projected residual in prefixes of 96 two-bit coefficients."""

import torch

from notes.lag_pq import response
from solutions.latent_residual import _tree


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


def _mask(levels, m):
    if m % 2 and levels[-1] > 15:
        raise ValueError("nonzero residual mask padding")
    return ((levels[:, None] >> torch.arange(8)) & 1).bool().view(-1, 4)[:m]


def _events(keep, layout):
    if any(t.dtype != torch.int16 or t.ndim != 1 or t.device.type != "cpu" for t in layout) or len(layout[0]) != len(keep):
        raise ValueError("invalid residual layout")
    order, sizes = layout
    _, plan = _tree(order.tolist(), sizes.tolist(), "cpu")
    if not plan:
        empty = torch.empty(0, dtype=torch.long)
        return empty, empty
    i, j = plan[0][:2]
    pair, group = torch.where(keep[i] ^ keep[j])
    left, right = 4 * i[pair] + group, 4 * j[pair] + group
    retained = keep.flatten()[left]
    return torch.where(retained, left, right), torch.where(retained, right, left)


SCALES = (0., .5, -.5, 1.)


def share(base, wire, projected, restored, limit, stats):
    mask, data, table = wire
    keep = _mask(mask, base[0] - 1)
    src, dst = _events(keep, base[3][1:3])
    stats.update(events=len(src), shared=0, scale_counts=[0, 0, 0], share_bytes=0,
                 joint_before=0., joint_after=0., contrast_before=0., contrast_after=0.)
    if not len(src):
        return wire
    z = projected.view(-1, 96)
    x, y = z[src], z[dst]
    q0 = restored.view(-1, 96)[src]
    levels = table.to(z.device).float().view(4, 4, 96)[:, src % 4]
    initial = ((x - q0).square() + y.square()).double().sum(1)
    contrast = (x - y - q0).square().double().sum(1)
    best, diff = initial, contrast
    choice = torch.zeros(len(src), device=z.device, dtype=torch.uint8)
    codes = torch.zeros_like(x, dtype=torch.uint8)
    for index, a in enumerate(SCALES[1:], 1):
        target = (x + a * y) / (1 + a * a)
        ids = (levels - target).abs().argmin(0)
        q = levels.gather(0, ids[None])[0]
        loss = ((x - q).square() + (y - a * q).square()).double().sum(1)
        delta = (x - y - (1 - a) * q).square().double().sum(1)
        take = (loss < best) & (delta <= contrast)
        best, diff = torch.where(take, loss, best), torch.where(take, delta, diff)
        choice.masked_fill_(take, index)
        codes = torch.where(take[:, None], ids.byte(), codes)
    before, baseline = float(initial.sum()), float(contrast.sum())
    stats.update(joint_before=before, joint_after=before, contrast_before=baseline, contrast_after=baseline)
    choice = choice.cpu()
    used = choice != 0
    if not used.any():
        return wire
    bits = torch.zeros((len(src) + 3) // 4, dtype=torch.uint8)
    for i in range(4):
        part = choice[i::4]
        bits[:len(part)] |= part << (2 * i)
    changed = data.clone()
    rows = keep.flatten().long().cumsum(0)[src[used]] - 1
    q = codes.cpu()[used]
    changed[rows] = q[:, 0::4] | (q[:, 1::4] << 2) | (q[:, 2::4] << 4) | (q[:, 3::4] << 6)
    trial = mask, changed, table, bits
    reserve = torch.zeros(36, 2, 8, 64, dtype=torch.uint8)
    if response._size(((base, trial), reserve)) > limit:
        return wire
    stats.update(shared=int(used.sum()), scale_counts=[int((choice == i).sum()) for i in (1, 2, 3)],
                 share_bytes=len(bits), joint_after=float(best.sum()), contrast_after=float(diff.sum()))
    return trial


def unpack(wire, n, decode, *, independent=False, layout=None):
    shared = layout is not None and len(wire) == 4
    levels, data, table = wire[:3] if shared else wire
    m = n - 1
    count = (m + 1) // 2 if independent else (m + 3) // 4
    if (not 2 <= n <= 32768 or levels.shape != (count,) or levels.dtype != torch.uint8
            or data.dtype != torch.uint8 or table.dtype != torch.float16
            or table.shape != (4, 384) or not torch.isfinite(table).all()):
        raise ValueError("invalid residual packet")
    if independent:
        keep = _mask(levels, m)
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
    if shared:
        src, dst = _events(keep, layout)
        bits = wire[3]
        if (not isinstance(bits, torch.Tensor) or bits.device.type != "cpu" or bits.dtype != torch.uint8
                or bits.shape != ((len(src) + 3) // 4,) or not bits.any()
                or len(src) % 4 and bits[-1] >> (2 * (len(src) % 4))):
            raise ValueError("invalid residual sharing codes")
        ids = ((bits[:, None] >> torch.arange(0, 8, 2)) & 3).flatten()[:len(src)]
        groups = z.view(-1, 96)
        active = ids != 0
        groups[dst[active]] = groups[src[active]] * z.new_tensor(SCALES)[ids[active].long(), None]
    return z


def check_share(decode):
    layout = torch.tensor([3, 0, 4, 1, 2], dtype=torch.int16), torch.tensor([3, 2], dtype=torch.int16)
    base = (6, 1., None, (None, *layout))
    mask = torch.tensor([0x49, 0xa0, 0], dtype=torch.uint8)
    data = torch.full((4, 24), 170, dtype=torch.uint8)
    table = torch.tensor([3, -1, 1, -3], dtype=torch.float16)[:, None].repeat(1, 384)
    wire = mask, data, table
    original = unpack(wire, 6, decode, independent=True)
    x = original.clone().view(5, 4, 96)
    x[3, 0], x[0, 1] = .5, -.5
    x[1, 2], x[2, 2] = 3., 3.
    stats = {}
    trial = share(base, wire, x, original, 100000, stats)
    assert trial[3].tolist() == [57] and stats["scale_counts"] == [1, 1, 1]
    assert torch.equal(unpack(trial, 6, decode, independent=True, layout=layout), x.view(5, 384))
    assert share(base, wire, x, original, 1, {}) is wire
    assert share(base, wire, original, original, 100000, {}) is wire
    zero = torch.zeros_like(original)
    assert share(base, wire, zero, zero, 100000, {}) is wire
    empty = mask * 0, data[:0], table
    assert share(base, empty, x, original, 100000, {}) is empty
    assert not unpack(empty, 6, decode, independent=True, layout=layout).any()
    for indices, bits in (([3, 0, 4, 1, 1], [57]), ([3, 0, 5, 1, 2], [57]),
                          (layout[0], []), (layout[0], [0]), (layout[0], [121]), (layout[0], [57, 0])):
        try:
            unpack((*wire, torch.tensor(bits, dtype=torch.uint8)), 6, decode, independent=True,
                   layout=(torch.as_tensor(indices, dtype=torch.int16), layout[1]))
        except ValueError:
            continue
        raise AssertionError("invalid shared residual packet accepted")
