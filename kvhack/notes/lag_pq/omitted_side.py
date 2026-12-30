"""One binary or ternary projection per position, restricted to omitted side groups."""

import torch

from notes.lag_pq import attention, disjoint_side, mass, response, side


PROFILES = ("omitted_side", "fractional_carry", "intact_boundary", "source_credit", "pooled_values", "ternary_side", "paired_side", "flank_side", "consensus_fit", "energy_key", "joint_output",
            "zero_innovation", "greedy_regret", "disjoint_side", "centered_readout", "residual_byte", "rank_transfer", "key_envelope", "sparse_fit")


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


def _ternary(c, energy):
    # For a diagonal Gram matrix, a coordinate helps at scale s iff |c_i|/h_i > s/2.
    a = c.abs().double().masked_fill(energy == 0, 0)
    h = energy.double().masked_fill(energy == 0, torch.inf)
    order = (a / h).argsort(dim=1, descending=True, stable=True)
    score = a.gather(1, order).cumsum(1).square() / h[order].cumsum(1)
    end = score.argmax(1, keepdim=True)
    keep = torch.arange(c.size(1), device=c.device) <= end
    return c.sign() * torch.zeros_like(keep).scatter_(1, order, keep) * (energy > 0)


def _paired_signs(right, positive):
    sign = torch.where(positive, 1., -1.)
    return torch.stack((sign * ~right, sign * right), 2).flatten(1)


def _propose(frozen, rot, entries, original, cache, ternary, paired):
    m = len(rot[0])
    c = torch.empty(m, 96, device="cuda")
    energy = c.new_empty(96)
    for key, cols, matrix in entries:
        current = _middle(cache, key).float()
        r = _middle(original, key).float() - current
        x = r if key[1] else frozen.rope(r[:, None], *rot, inverse=True)[:, 0]
        c[:, cols] = x @ matrix.T
        if ternary:
            energy[cols] = matrix.square().sum(1)
    signs = _ternary(c, energy) if ternary else torch.where(c >= 0, 1., -1.)
    dense = _evaluate(frozen, rot, entries, original, cache, signs, ternary)
    if not paired:
        return (*dense, None)
    left, right = c[:, ::2], c[:, 1::2]
    pick = right.abs() > left.abs()
    positive = torch.where(pick, right, left) >= 0
    sparse = _paired_signs(pick, positive)
    codes = torch.stack((pick, positive), 2).flatten(1)
    a, x, old = dense
    b, y, new = _evaluate(frozen, rot, entries, original, cache, sparse, False, codes)
    use = b > a
    changed = {key: torch.where(use, new[key], old[key]) for key in old}
    return torch.where(use, b, a), torch.where(use[:, None], y, x), changed, use


def _evaluate(frozen, rot, entries, original, cache, signs, ternary, codes=None):
    m = len(signs)
    dot = signs.new_zeros(m)
    norm = signs.new_zeros(m)
    updates = []
    for entry in entries:
        key = entry[0]
        current = _middle(cache, key).float()
        r = _middle(original, key).float() - current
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
    if ternary:
        bits = mass._pack((signs > 0).byte() + 2 * (signs < 0).byte())
    else:
        shifts = torch.arange(8, device="cuda", dtype=torch.uint8)
        if codes is None:
            codes = signs > 0
        bits = (codes.byte().view(m, 12, 8) << shifts).sum(2).byte()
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


def repair(frozen, basis, original, cache, packet, limit, stats, *, ternary=False, paired=False, disjoint=False,
           readout_queries=None):
    n = cache[0][0].size(2)
    keep = side._mask(packet[0][1][0], n - 1)[:-64]
    rot = _rotation(frozen, n)
    groups = _groups(basis)
    proposals = [_propose(frozen, rot, group, original, cache, ternary, paired) for group in groups]
    gains, payloads, changes, modes = zip(*proposals, strict=True)
    gains = torch.stack(gains, 1).cpu()
    if not torch.isfinite(gains).all():
        raise ValueError("nonfinite side gains")
    best, group = gains.masked_fill(keep, 0).max(1)
    rows = best.argsort(descending=True, stable=True)
    rows = rows[best[rows] > 0]
    ids = (4 * rows + group[rows]).int()
    if paired:
        ids = 2 * ids + torch.stack(modes, 1).cpu()[rows, group[rows]].int()
    payloads = torch.stack(payloads, 1).cpu()
    data = payloads[rows, group[rows]]
    result = _allocate(packet, ids, data, limit)
    count = len(result[2][0]) if result is not packet else 0
    sent = rows[:count]
    if paired:
        stats["side_paired"] = int((ids[:count] % 2).sum())
    if ternary:
        stats["side_zeros"] = int((mass._unpack(data[:count, 2:], 96) == 0).sum())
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
    if readout_queries is not None:
        from notes.lag_pq import centered_readout
        return centered_readout.replace(frozen, basis, original, cache, readout_queries, result, keep, payloads, stats)
    if disjoint:
        return disjoint_side.extend(groups, result, limit, keep, gains, payloads, stats)
    return result


def apply(frozen, basis, cache, mask, patch, *, ternary=False, paired=False, previous=None, disjoint=False):
    n = cache[0][0].size(2)
    if (n < 193 or not isinstance(patch, tuple) or len(patch) != 2
            or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" for t in patch)
            or mask.dtype != torch.uint8 or mask.shape != (n // 2,) or mask.device.type != "cpu"):
        raise ValueError("invalid omitted side packet")
    ids, data = patch
    packed = disjoint and ids.dtype == torch.uint8
    if packed:
        ids = disjoint_side.unpack(ids, _groups(basis), n - 65)
    if paired:
        if ids.dtype != torch.int32 or ids.ndim != 1:
            raise ValueError("invalid paired side indices")
        modes, ids = ids % 2, ids // 2
    if (ids.dtype != torch.int32 or ids.ndim != 1 or not 0 < len(ids) <= (4 if packed else 1) * (n - 65)
            or (ids < 0).any() or (ids >= 4 * (n - 65)).any() or (not packed and len((ids // 4).unique()) != len(ids))
            or side._mask(mask, n - 1).flatten()[ids.long()].any()
            or data.dtype != torch.uint8 or data.shape != (len(ids), 22 if ternary else 14) or not data.is_contiguous()):
        raise ValueError("invalid omitted side indices or payload")
    if previous is not None:
        first = torch.full((n - 65,), -1, dtype=torch.int32)
        first[previous.long() // 4] = previous
        prior = first[ids.long() // 4]
        if (prior < 0).any() or (prior == ids).any():
            raise ValueError("invalid second omitted group")
    scale = data[:, :2].contiguous().view(torch.float16)
    if not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError("invalid omitted side scale")
    if ternary:
        digits = data[:, 2:]
        if (digits >= 243).any() or (digits[:, -1] >= 3).any() or not digits.any(1).all():
            raise ValueError("invalid ternary side digits")
        signs = mass._unpack(digits, 96).cuda()
    else:
        shifts = torch.arange(8, dtype=torch.uint8)
        bits = ((data[:, 2:, None] >> shifts) & 1).flatten(1)
        signs = torch.where(bits.bool(), 1., -1.)
        if paired:
            sparse = _paired_signs(bits[:, ::2].bool(), bits[:, 1::2].bool())
            signs = torch.where(modes[:, None].bool(), sparse, signs)
        signs = signs.cuda()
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


def check(frozen, *, ternary=False, paired=False):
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
        return repair(frozen, basis, source, [(k, v)], packet, limit, stats, ternary=ternary, paired=paired)

    assert trial([(k, v)]) is packet and trial(original, 1) is packet
    mask.fill_(255)
    mask[-1] = 15
    assert trial(original) is packet
    mask.zero_()
    assert len(trial(original)[2][0]) == 4
    mask[0], mask[1] = 32, 16
    ids, data = trial(original)[2]
    assert sorted(ids.tolist()) == ([0, 12, 18] if paired else [0, 6, 9]) and stats["side_heads"] == 2
    assert data[ids == 0, :2].contiguous().view(torch.float16).item() == torch.tensor(105 / 101).half().item()
    (key, value), = apply(frozen, basis, [(k.clone(), v.clone())], mask, (ids, data), ternary=ternary, paired=paired)
    torch.testing.assert_close(key, original[0][0], rtol=0, atol=.008)
    assert torch.equal(value[:, :, 2:], v[:, :, 2:]) and torch.equal(value[:, :, 0], v[:, :, 0])
    error = sum((a.double() - b.double()).square().sum() for a, b in zip(original[0], (key, value), strict=True))
    assert abs(float(error) - stats["side_after"]) < 1e-8 and stats["side_after"] < stats["side_before"]
    invalid_mask = mask.clone()
    invalid_mask[-1] = 16
    try:
        apply(frozen, basis, [(k, v)], invalid_mask, (ids, data), ternary=ternary, paired=paired)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted nonzero mask padding")
    bad_scale = data.clone()
    bad_scale[0, :2] = 0
    invalid = [(ids.long(), data), (ids - 1, data), (ids + 8 * n, data), (ids * 0, data),
               (torch.tensor([0, 1, 6], dtype=torch.int32), data), (ids, data[:, 1:]),
               (ids, bad_scale), (torch.tensor([0, 5, 9], dtype=torch.int32) * (2 if paired else 1), data)]
    if paired:
        assert stats["side_paired"] == 0
        skew[:8, :8] = torch.eye(8, device="cuda")
        original[0][1][0, 0, 1, :8] = v.new_tensor([-3, 1, 1, -3, 3, 1, 1, 3])
        mixed = trial(original)[2]
        assert sorted(mixed[0].tolist()) == [1, 12, 18] and stats["side_paired"] == 1
        assert mixed[1][mixed[0] == 1, 2].item() == 0b11100100
        (key, value), = apply(frozen, basis, [(k.clone(), v.clone())], mask, mixed, paired=True)
        assert torch.equal(value[0, 0, 1, :8], v.new_tensor([-3, 0, 0, -3, 3, 0, 0, 3]))
        torch.testing.assert_close(key, original[0][0], rtol=0, atol=.008)
        invalid.append((torch.tensor([0, 1, 18], dtype=torch.int32), data))
    if ternary:
        assert stats["side_zeros"] == 3 * 96 - 4
        for col, symbol in ((2, 243), (-1, 3), (slice(2, None), 0)):
            bad = data.clone()
            bad[0, col] = symbol
            invalid.append((ids, bad))
        # Compare with full enumeration, including unequal norms and a nonmonotone prefix score.
        for c, h in (([100, -1, 4], [100, 1, 10]), ([2, .4, -1.9], [2, 1, 5]), ([0, 0, 0], [1, 0, 2])):
            corr, weight = (k.new_tensor(x, dtype=torch.float64) for x in (c, h))
            directions = torch.cartesian_prod(*([corr.new_tensor([-1, 0, 1])] * 3))
            def gain(b):
                energy = b.square() @ weight
                return torch.where(energy > 0, (b @ corr).clamp_min(0).square() / energy, 0.)
            torch.testing.assert_close(gain(_ternary(corr[None], weight))[0], gain(directions).max())
    for bad in invalid:
        try:
            apply(frozen, basis, [(k, v)], mask, bad, ternary=ternary, paired=paired)
        except ValueError:
            continue
        raise AssertionError("accepted invalid omitted side packet")


def check_disjoint(frozen):
    disjoint_side.check()
    n = 196
    matrix = torch.eye(96, 128, device="cuda")
    basis = [(8 + i, None, None, matrix) for i in range(4)]
    blank = torch.zeros(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
    target = blank.clone()
    target[0, :4, 1:-64, :96] = 1
    mask = torch.zeros(n // 2, dtype=torch.uint8)
    packet = ((None, (mask,)), None)
    stats = {}
    args = frozen, basis, [(blank, target)], [(blank, blank)], packet, 8192, stats
    first = repair(*args)
    packed = repair(*args, disjoint=True)
    bitmap, data = packed[2]
    assert stats["extras"] == stats["beside"] > 0 and response._size(packed) <= response._size(first)
    assert disjoint_side._fingerprint(first)[1] == stats["first_sha256"]
    (_, old), = apply(frozen, basis, [(blank, blank.clone())], mask, first[2])
    (_, new), = apply(frozen, basis, [(blank, blank.clone())], mask, packed[2], disjoint=True)
    assert torch.equal(old[:, 0], new[:, 0]) and torch.equal(old[:, 0], target[:, 0])
    assert float((new != old).sum()) == stats["extra_gain"] == 96 * stats["extras"]
    assert torch.equal(new[:, :, :1], blank[:, :, :1]) and torch.equal(new[:, :, -64:], blank[:, :, -64:])
    zero = data.clone()
    zero[0, :2] = 0
    for main, bits, payload in ((mask | 1, bitmap, data), (mask, bitmap, data[:-1]),
                                (mask, bitmap.long(), data), (mask, bitmap, zero)):
        try:
            apply(frozen, basis, [(blank, blank.clone())], main, (bits, payload), disjoint=True)
        except ValueError:
            continue
        raise AssertionError("accepted corrupt disjoint patch")
