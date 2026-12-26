"""One signed projection per position, restricted to omitted side groups."""

import torch

from notes.lag_pq import attention, response, side


def _groups(basis):
    groups = [[] for _ in range(4)]
    for (layer, head), streams in attention._heads(basis).items():
        for kind, (offset, _, matrix) in streams.items():
            end = offset + len(matrix)
            for g in range(offset // 96, (end - 1) // 96 + 1):
                lo, hi = max(offset, g * 96), min(end, (g + 1) * 96)
                groups[g].append(((layer, kind, head), slice(lo - 96 * g, hi - 96 * g),
                                  matrix[lo - offset:hi - offset]))
    return groups


def _middle(cache, key):
    layer, kind, head = key
    return cache[layer][kind][0, head, 1:-64]


def _rotation(frozen, n):
    return tuple(t[1:-64] for t in frozen.rope_cos_sin(n, 128, "cuda"))


def _direction(frozen, rot, signs, entry):
    (_, kind, _), cols, matrix = entry
    u = signs[:, cols] @ matrix
    return u if kind else frozen.rope(u[:, None], *rot)[:, 0]


def _propose(frozen, rot, entries, original, cache):
    m = len(rot[0])
    signs = torch.empty(m, 96, device="cuda")
    dot = signs.new_zeros(m)
    norm = signs.new_zeros(m)
    updates = []
    for entry in entries:
        key, cols, matrix = entry
        current = _middle(cache, key).float()
        r = _middle(original, key).float() - current
        x = r if key[1] else frozen.rope(r[:, None], *rot, inverse=True)[:, 0]
        signs[:, cols] = torch.where(x @ matrix.T >= 0, 1., -1.)
        u = _direction(frozen, rot, signs, entry)
        dot += (r * u).sum(1)
        norm += u.square().sum(1)
        updates.append((key, current, u))
    scale = (dot / norm).half()
    scale.masked_fill_(~torch.isfinite(scale) | (scale <= 0) | (norm == 0), 0)
    gain = torch.zeros(m, device="cuda", dtype=torch.float64)
    changed = {}
    for key, current, u in updates:
        delta = (current + scale.float()[:, None] * u).bfloat16().double() - current.double()
        r = _middle(original, key).double() - current.double()
        gain += (delta * (2 * r - delta)).sum(1)
        changed[key] = delta.ne(0).any(1)
    shifts = torch.arange(8, device="cuda", dtype=torch.uint8)
    bits = ((signs > 0).byte().view(m, 12, 8) << shifts).sum(2).byte()
    return gain, torch.cat((scale.view(torch.uint8).view(m, 2), bits), 1), changed


def _allocate(packet, ids, data, limit):
    lo, hi = 0, len(ids)
    result = packet
    while lo < hi:
        mid = (lo + hi + 1) // 2
        trial = (*packet, (ids[:mid].clone(), data[:mid].clone()))
        if response._size(trial) <= limit:
            lo, result = mid, trial
        else:
            hi = mid - 1
    return result


def repair(frozen, basis, original, cache, packet, limit, stats):
    n = cache[0][0].size(2)
    keep = side._mask(packet[0][1][0], n - 1)[:-64]
    rot = _rotation(frozen, n)
    proposals = [_propose(frozen, rot, group, original, cache) for group in _groups(basis)]
    gains, payloads, changes = zip(*proposals, strict=True)
    gains = torch.stack(gains, 1).cpu()
    if not torch.isfinite(gains).all():
        raise ValueError("nonfinite side gains")
    best, group = gains.masked_fill(keep, 0).max(1)
    rows = best.argsort(descending=True, stable=True)
    rows = rows[best[rows] > 0]
    ids = (4 * rows + group[rows]).int()
    data = torch.stack(payloads, 1).cpu()[rows, group[rows]]
    result = _allocate(packet, ids, data, limit)
    count = len(result[2][0]) if result is not packet else 0
    sent = rows[:count]
    touched = {}
    for g, changed in enumerate(changes):
        selected = sent[group[sent] == g].cuda()
        for key, flags in changed.items():
            touched[key] = flags[selected].any() | touched.get(key, False)
    before = sum((_middle(original, key).double() - _middle(cache, key).double()).square().sum()
                 for key in touched)
    stats.update(side_rows=count, side_heads=int(torch.stack(list(touched.values())).sum()),
                 side_counts=torch.bincount(group[sent], minlength=4).tolist(),
                 side_before=float(before), side_after=float(before) - float(best[sent].sum()))
    return result


def apply(frozen, basis, cache, mask, patch):
    n = cache[0][0].size(2)
    if (n < 193 or not isinstance(patch, tuple) or len(patch) != 2
            or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" for t in patch)
            or mask.dtype != torch.uint8 or mask.shape != (n // 2,) or mask.device.type != "cpu"):
        raise ValueError("invalid omitted side packet")
    ids, data = patch
    if (ids.dtype != torch.int32 or ids.ndim != 1 or not 0 < len(ids) <= n - 65
            or (ids < 0).any() or (ids >= 4 * (n - 65)).any() or len((ids // 4).unique()) != len(ids)
            or side._mask(mask, n - 1).flatten()[ids.long()].any()
            or data.dtype != torch.uint8 or data.shape != (len(ids), 14) or not data.is_contiguous()):
        raise ValueError("invalid omitted side indices or payload")
    scale = data[:, :2].contiguous().view(torch.float16)
    if not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError("invalid omitted side scale")
    shifts = torch.arange(8, dtype=torch.uint8)
    bits = ((data[:, 2:, None] >> shifts) & 1).flatten(1)
    signs = torch.where(bits.bool(), 1., -1.).cuda()
    rot = _rotation(frozen, n)
    # Match encoder matmul shapes even when very few rows fit.
    for g, entries in enumerate(_groups(basis)):
        take = ids % 4 == g
        rows = (ids[take].long() // 4).cuda()
        dense = signs.new_zeros(n - 65, 96)
        dense[rows] = signs[take]
        step = scale[take].float().cuda()
        for entry in entries:
            dst = _middle(cache, entry[0])
            u = _direction(frozen, rot, dense, entry)
            dst[rows] = (dst[rows].float() + step * u[rows]).bfloat16()
    return cache


def check(frozen):
    n = 196
    k = torch.zeros(1, 8, n, 128, dtype=torch.bfloat16, device="cuda")
    v = torch.zeros_like(k)
    skew = torch.zeros(96, 128, device="cuda")
    skew[0, 0], skew[1, 1] = 1, 10
    crossing = skew.new_zeros(98, 128)
    crossing[0, 0] = crossing[96, 0] = 1
    basis = [(8, None, None, skew), (1, None, None, crossing),
             (9, None, None, skew.new_zeros(95, 128)), (10, None, None, skew.new_zeros(95, 128))]
    original = [(k.clone(), v.clone())]
    original[0][1][0, 0, [1, 4], :2] = v.new_tensor([5, 10])
    angles = torch.tensor([2., 3.], device="cuda")
    original[0][0][0, 1, 2:4, 0] = -angles.cos()
    original[0][0][0, 1, 2:4, 64] = -angles.sin()
    mask = torch.zeros(n // 2, dtype=torch.uint8)
    mask[0], mask[1] = 32, 16
    packet = ((None, (mask,)), None)
    stats = {}

    def trial(source, limit=8192):
        return repair(frozen, basis, source, [(k, v)], packet, limit, stats)

    assert trial([(k, v)]) is packet and trial(original, 1) is packet
    mask.fill_(255)
    mask[-1] = 15
    assert trial(original) is packet
    mask.zero_()
    assert len(trial(original)[2][0]) == 4
    mask[0], mask[1] = 32, 16
    ids, data = trial(original)[2]
    assert sorted(ids.tolist()) == [0, 6, 9] and stats["side_heads"] == 2
    assert data[ids == 0, :2].contiguous().view(torch.float16).item() == torch.tensor(105 / 101).half().item()
    (key, value), = apply(frozen, basis, [(k.clone(), v.clone())], mask, (ids, data))
    torch.testing.assert_close(key, original[0][0], rtol=0, atol=.008)
    assert torch.equal(value[:, :, 2:], v[:, :, 2:]) and torch.equal(value[:, :, 0], v[:, :, 0])
    error = sum((a.double() - b.double()).square().sum() for a, b in zip(original[0], (key, value), strict=True))
    assert abs(float(error) - stats["side_after"]) < 1e-8 and stats["side_after"] < stats["side_before"]
    invalid_mask = mask.clone()
    invalid_mask[-1] = 16
    try:
        apply(frozen, basis, [(k, v)], invalid_mask, (ids, data))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted nonzero mask padding")
    bad_scale = data.clone()
    bad_scale[0, :2] = 0
    for bad in ((ids.long(), data), (ids - 1, data), (ids + 4 * n, data), (ids * 0, data),
                (torch.tensor([0, 1, 6], dtype=torch.int32), data), (ids, data[:, 1:]),
                (ids, bad_scale), (torch.tensor([0, 5, 9], dtype=torch.int32), data)):
        try:
            apply(frozen, basis, [(k, v)], mask, bad)
        except ValueError:
            continue
        raise AssertionError("accepted invalid omitted side packet")
