import hashlib
import io
from itertools import accumulate, product

import torch

from notes.lag_pq import attention, response, side


def allocate(scores, budget):
    """Exact for frozen additive integer gains. Shared heads need not be additive."""
    increments, lumps = [], []
    for i, (g, h) in enumerate(scores):
        if 2 * g >= h:
            increments.extend((v, i) for v in (g, h - g) if v > 0)
        else:
            lumps.append((h, g, i))
    increments.sort(key=lambda t: -t[0])
    lumps.sort(key=lambda t: -t[0])
    regular = list(accumulate((v for v, _ in increments), initial=0))
    full = list(accumulate((h for h, _, _ in lumps), initial=0))
    # Two half-used lumps lose to the better full one at equal cost.
    suffix = [None] * len(lumps)
    best = None
    for j in reversed(range(len(lumps))):
        entry = lumps[j][1], -j
        best = entry if best is None else max(best, entry)
        suffix[j] = best

    def consider(value, k, half=None):
        nonlocal winner
        cost = 2 * k + (half is not None)
        count = min(budget - cost, len(increments))
        key = value + regular[count], -cost - count
        if winner is None or key > winner[0]:
            winner = key, count, k, half

    winner = prefix = None
    for k in range(min(budget // 2, len(lumps)) + 1):
        consider(full[k], k)
        if k == len(lumps) or 2 * k == budget:
            break
        gain, neg = suffix[k]
        consider(full[k] + gain, k, -neg)
        if prefix is not None:
            loss, neg = prefix
            consider(full[k + 1] + loss, k, -neg)
        h, g, _ = lumps[k]
        entry = g - h, -k
        prefix = entry if prefix is None else max(prefix, entry)

    (value, cost), count, k, half = winner
    states = [0] * len(scores)
    for _, i in increments[:count]:
        states[i] += 1
    for _, _, i in lumps[:k + (half is not None and half < k)]:
        states[i] = 2
    if half is not None:
        states[lumps[half][2]] = 1
    assert sum(states) == -cost <= budget
    assert sum((0, g, h)[s] for s, (g, h) in zip(states, scores, strict=True)) == value
    return states, value


def _binary(x):
    levels = []
    for mask in (x < 0, x >= 0):
        levels.append((x * mask).sum(0) / mask.sum(0).clamp_min(1))
    table = torch.stack(levels).half()
    lo, hi = table.float()
    bits = (x - hi).abs() < (x - lo).abs()
    shifts = torch.arange(8, device=x.device, dtype=torch.uint8)
    code = (bits.view(-1, 12, 8).byte() << shifts).sum(2).byte()
    return code.cpu(), table.cpu(), torch.where(bits, hi, lo)


def _pack(states, binary, packed, table):
    mask = (states.view(-1, 4) << torch.arange(0, 8, 2)).sum(1).byte()
    data = torch.cat((binary[states == 1].flatten(), packed[0].view(-1, 24)[states == 2].flatten()))
    return mask, data, packed[1], table


def unpack(wire, n, decode):
    if not isinstance(wire, tuple) or len(wire) != 4 or not 2 <= n <= 32768:
        raise ValueError("invalid mixed side packet")
    for x, dtype, shape in zip(wire, (torch.uint8, torch.uint8, torch.float16, torch.float16),
                               ((n - 1,), None, (4, 384), (2, 384)), strict=True):
        if (not isinstance(x, torch.Tensor) or x.device.type != "cpu" or x.dtype != dtype
                or x.layout != torch.strided or not x.is_contiguous() or x.storage_offset()
                or x.untyped_storage().nbytes() != x.nbytes or (shape and x.shape != shape)):
            raise ValueError("invalid mixed side field")
    mask, data, full, table = wire
    states = ((mask[:, None] >> torch.arange(0, 8, 2)) & 3).flatten()
    one, two = states == 1, states == 2
    end = int(one.sum()) * 12
    if (not end or (states == 3).any() or data.shape != (end + 24 * int(two.sum()),)
            or not torch.isfinite(full).all() or not torch.isfinite(table).all()):
        raise ValueError("invalid mixed side payload")
    codes = torch.zeros(len(states), 24, dtype=torch.uint8)
    codes[two] = data[end:].view(-1, 24)
    z = decode((codes.view(-1, 96), full))
    groups = z.view(-1, 96)
    groups[~two.cuda()] = 0
    bits = (data[:end].view(-1, 1).cuda() >> torch.arange(8, device=z.device)) & 1
    cols = (one.nonzero().cuda() % 4) * 96 + torch.arange(96, device=z.device)
    groups[one.cuda()] = table.cuda().float()[bits.view(-1, 96), cols]
    return z


def select(codec, base, sparse, packed, x, restored, gain, benefit, fraction, cache, rotation, limit):
    n = base[0]
    reserve = torch.zeros(36, 2, 8, 64, dtype=torch.uint8)
    buf = io.BytesIO()
    torch.save((base, sparse), buf)
    original = response._size(((base, sparse), reserve))
    limit = min(limit, original)
    binary, table, received = _binary(x)
    prior = side.projected_gain(x, restored)
    scale = prior.abs().sum() / benefit.abs().sum().clamp_min(1e-12)
    g = ((1 - fraction) * side.projected_gain(x, received)
         + fraction * scale * attention.scores(cache, codec.side, received, rotation))
    scores = torch.stack((g, gain), -1).view(-1, 2).double()
    if not torch.isfinite(scores).all() or not torch.isfinite(table).all():
        raise ValueError("nonfinite mixed side options")
    peak = scores.abs().max()
    fixed = (scores / (peak if peak else 1) * 2**36).round().long().cpu()
    keep = side._mask(sparse[0], n - 1)
    baseline = int(fixed[keep.flatten(), 1].sum())
    mask = torch.zeros(n - 1, dtype=torch.uint8)
    low, high = 0, 2 * len(fixed) + 1
    while high - low > 1:
        mid = (low + high) // 2
        trial = mask, torch.zeros(12 * mid, dtype=torch.uint8), packed[1], table
        if response._size(((base, trial), reserve)) <= limit:
            low = mid
        else:
            high = mid
    states, value = allocate(fixed.tolist(), low)
    states = torch.tensor(states, dtype=torch.uint8)
    control = int(fixed[:, 1].clamp_min(0).sort(descending=True).values[:low // 2].sum())
    assert value >= control
    sparse_z = restored.view(-1, 4, 96).masked_fill(~keep.cuda()[:, :, None], 0).view_as(x)
    wire, size, z = sparse, original, sparse_z
    if value > baseline and (states == 1).any():
        trial = _pack(states, binary, packed, table)
        trial_size = response._size(((base, trial), reserve))
        if trial_size <= limit:
            wire, size = trial, trial_size
            z = unpack(wire, n, codec.frozen_ops.Frozen.unpack)
            expected = torch.zeros_like(x).view(-1, 96)
            for i, option in enumerate((received, restored), 1):
                take = (states == i).cuda()
                expected[take] = option.view(-1, 96)[take]
            assert torch.equal(z, expected.view_as(x))
    if wire is sparse:
        states = 2 * keep.flatten().byte()
    codec.last_stats.update(original_sha256=hashlib.sha256(buf.getbuffer()).hexdigest(),
                            sparse_reserved=original, reserved_size=size, units=low,
                            sparse_groups=len(sparse[1]), binary_groups=int((states == 1).sum()),
                            full_groups=int((states == 2).sum()), side_bytes=wire[1].nbytes,
                            proxy_sparse=baseline, proxy_full=control, proxy_best=value,
                            changed_rows=int((z != sparse_z).any(1).sum()),
                            projected_before=float((x - sparse_z).square().double().sum()),
                            projected_after=float((x - z).square().double().sum()))
    return wire


def check(frozen):
    for scores in ([(2, 4)], [(0, 0), (-1, -3), (3, -4)], [(4, 9), (1, 8), (-1, 2)],
                   [(3, 7), (0, 6), (3, 4), (4, 8), (-2, -1)], [(2, 5), (2, 5), (1, 1)]):
        for budget in range(2 * len(scores) + 2):
            states, value = allocate(scores, budget)
            exact = max((sum((0, g, h)[s] for (g, h), s in zip(scores, choices, strict=True)), -sum(choices))
                        for choices in product(range(3), repeat=len(scores)) if sum(choices) <= budget)
            assert (value, -sum(states)) == exact
    assert allocate([(4, 9), (1, 8)], 3)[0] == [1, 2]
    x = ((torch.arange(3 * 384, device="cuda") % 13) - 6).view(3, 384).float()
    x[:, :3] = torch.tensor([1., -1., 0.], device="cuda")
    binary, table, one = _binary(x)
    assert table[:, :3].tolist() == [[0., -1., 0.], [1., 0., 0.]]
    packed = frozen.Frozen.pack(x)
    full = frozen.Frozen.unpack(packed)
    states = torch.tensor([1, 0, 2, 1, 2, 1, 0, 2, 0, 1, 1, 0], dtype=torch.uint8)
    wire = _pack(states, binary, packed, table)
    actual = unpack(wire, 4, frozen.Frozen.unpack).view(-1, 96)
    for i, state in enumerate(states.tolist()):
        assert torch.equal(actual[i], (torch.zeros_like(x), one, full)[state].view(-1, 96)[i])
    mask, data, levels, table = wire
    from types import SimpleNamespace
    mock = SimpleNamespace(side=(), last_stats={}, frozen_ops=frozen)
    for source, limit in ((x, 0), (torch.zeros_like(x), 10**6)):
        pair = frozen.Frozen.pack(source)
        restored = frozen.Frozen.unpack(pair)
        benefit = source.new_zeros(3, 4)
        gain = attention.blend(side.projected_gain(source, restored), benefit, .25)
        sparse = side.marginal(pair, gain, 4)
        assert select(mock, (4,), sparse, pair, source, restored, gain, benefit, .25,
                      (None, None, None), None, limit) is sparse
        assert mock.last_stats["binary_groups"] == mock.last_stats["changed_rows"] == 0
    for bad in (wire[:2], (mask | 3, *wire[1:]), (mask, data[:-1].clone(), levels, table),
                (mask, data.repeat(2), levels, table), (mask, data.repeat(2)[:len(data)], levels, table),
                (mask, data.view(-1, 12), levels, table), (mask, data, levels, table.float()),
                (mask, data, levels * float("nan"), table), (mask, data, levels, table[:1].clone())):
        try:
            unpack(bad, 4, frozen.Frozen.unpack)
        except ValueError:
            continue
        raise AssertionError("accepted invalid mixed side packet")
