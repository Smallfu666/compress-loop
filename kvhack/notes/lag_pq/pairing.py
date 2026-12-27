from collections import Counter
from fractions import Fraction
from itertools import groupby

import torch

from notes.latent_residual.conditional import layout
from solutions.latent_residual import _rotate, _tree


PROFILES = ("same_token", "single_tree", "spatial_tree")
ALIGNED = ("aligned_pair", "aligned_tree")


def _blocks(rows, histories, depth):
    if len(rows) == 1:
        return [rows]
    if depth == 8:
        parts = ([i] for i in rows)
    else:
        groups = groupby(rows, key=lambda i: histories[i][depth:depth + 1])
        parts = (block for _, group in groups for block in _blocks(list(group), histories, depth + 1))
    bins = {}
    for block in parts:
        while len(block) in bins:
            block = bins.pop(len(block)) + block
        bins[len(block)] = block
    # Larger blocks first keep every complete subtree aligned to its own width.
    return [bins[size] for size in sorted(bins, reverse=True)]


def suffix_order(ids, order, sizes):
    tokens = ids.tolist()
    histories = [tokens[max(0, i - 7):i + 1][::-1] for i in range(len(tokens))]
    before, after = [0] * len(tokens), [0] * len(tokens)
    result = []
    for group in order.split(sizes.tolist()):
        rows = group.tolist()
        arranged = [i for block in _blocks(rows, histories, 1) for i in block]
        result.extend(arranged)
        for indices, lengths in ((rows, before), (arranged, after)):
            for i, j in zip(indices[::2], indices[1::2]):
                for a, b in zip(histories[i], histories[j]):
                    if a != b:
                        break
                    lengths[i] += 1
                lengths[j] = lengths[i]
    counts = dict.fromkeys(("better", "worse", "equal", "new", "lost", "unpaired"), 0)
    for a, b in zip(before, after, strict=True):
        if not a or not b:
            key = "unpaired" if a == b else "new" if b else "lost"
        else:
            key = "equal" if a == b else "better" if b > a else "worse"
        counts[key] += 1
    counts["gain"] = sum(after) - sum(before)
    return order.new_tensor(result), {"suffix_" + k: v for k, v in counts.items()}


def check_suffix():
    for tokens in ([1, 9, 2, 9, 2, 9, 3, 9], [7] * 13, [1, 65537, 1, 65537, 2],
                   list(range(9)), [0, 1, 2] * 7 + [0]):
        ids = torch.tensor(tokens)
        order, sizes = layout(ids, 1)
        perm, stats = suffix_order(ids, order, sizes)
        assert stats["suffix_gain"] >= 0 and stats["suffix_new"] == stats["suffix_lost"]
        if tokens[0] == 1 and tokens[1] == 9:
            assert perm.tolist()[-4:] == [3, 5, 1, 7] and stats["suffix_gain"] == 4
        assert ids[order.long()].tolist() == ids[perm.long()].tolist()
        n = len(tokens)
        _, plan = _tree(perm.tolist(), sizes.tolist(), "cuda")
        basis = torch.eye(n, device="cuda")
        z = basis.clone()
        _rotate(z, plan)
        torch.testing.assert_close(z @ z.T, basis)
        histories = [tuple(tokens[max(0, i - 7):i + 1]) for i in range(n)]
        for h in set(histories):
            tied = [i for i in perm.tolist() if histories[i] == h]
            assert tied == sorted(tied)
        for level, (_, right, _, _) in enumerate(plan, 1):
            width = 2 ** level
            supports = [row.nonzero().flatten().tolist() for row in z[right].cpu()]
            for depth in range(1, 9):
                keys = [h[-depth:] for h in histories]
                expected = sum(count // width for count in Counter(keys).values())
                actual = sum(len(row) == width and len({keys[i] for i in row}) == 1 for row in supports)
                assert actual == expected
        _rotate(z, reversed(plan))
        torch.testing.assert_close(z, basis)


def aligned(plan, mode):
    if not plan:
        return []
    left, right = plan[0][:2]
    pairs = {(min(i, j), max(i, j)): (j, 1 if i < j else -1)
             for i, j in zip(left.tolist(), right.tolist(), strict=True)}
    rows, signs, sizes = [], [], []
    for i, j in pairs:
        if (i - 1, j - 1) in pairs or (i + 1, j + 1) not in pairs:
            continue
        start = len(rows)
        while (i, j) in pairs:
            row, sign = pairs[i, j]
            rows.append(row)
            signs.append(sign)
            i, j = i + 1, j + 1
        sizes.append(len(rows) - start)
    if not rows:
        return []
    _, levels = _tree(list(range(len(rows))), sizes, left.device)
    if mode == "aligned_pair":
        levels = levels[:1]
    idx = left.new_tensor(rows)
    s = left.new_tensor(signs)[:, None]
    # Conjugating each rotation by the signs keeps the original detail orientation.
    return [(idx[i], idx[j], a, b * s[i] * s[j]) for i, j, a, b in levels]


def group_ids(order, sizes):
    # Group indices come from the validated permutation, never the lossy predictor labels.
    group = [None] * len(order)
    offset = 0
    for g, n in enumerate(sizes):
        for row in order[offset:offset + n]:
            group[row] = g
        offset += n
    return group


def root_matches(order, sizes):
    group = group_ids(order, sizes)
    edges = {}
    for pos, (g, h) in enumerate(zip(group, group[1:])):
        if g == h:
            continue
        key = (min(g, h), max(g, h))
        first, last, count = edges.get(key, (pos, -2, 0))
        if pos > last + 1:
            edges[key] = first, pos, count + 1
    ranked = []
    for (g, h), (first, _, count) in edges.items():
        total = sizes[g] * sizes[h]
        if count >= 2 and 4 * count**2 >= total:
            ranked.append((Fraction(-count**2, total), first))
    used, matches = set(), []
    for _, first in sorted(ranked):
        g, h = group[first:first + 2]
        if g not in used and h not in used:
            matches.append((g, h))
            used.update((g, h))
    return matches


def root_level(order, sizes, roots):
    matches = root_matches(order.tolist(), sizes.tolist())
    if not matches:
        return []
    i, j = roots[roots.new_tensor(matches)].T
    scale = torch.full((len(matches), 1), 2 ** -.5, device=roots.device)
    return [(i, j, scale, scale)]


def check_root_pair():
    for tokens, expected in (([0, 1, 0], []), ([0] * 7 + [1], []), (([0] * 7 + [1]) * 4, []),
                             (([0] * 4 + [1]) * 2, [(0, 1)]), ([0, 1, 2] * 3, [(0, 1)]),
                             ([1, 65537] * 3, [(0, 1)]), ([2, 1, 0, 1, 0, 1, 0, 2], [(1, 0)]),
                             ([3, 2, 1, 0] * 3, [(3, 2), (1, 0)])):
        order, sizes = layout(torch.tensor(tokens), 1)
        roots, plan = _tree(order.tolist(), sizes.tolist(), "cuda")
        assert root_matches(order.tolist(), sizes.tolist()) == expected
        extra = root_level(order, sizes, roots)
        assert bool(extra) == bool(expected)
        old = plan + aligned(plan, "aligned_pair")
        x = torch.eye(len(tokens), device="cuda")
        z = x.clone()
        _rotate(z, old)
        before = z.clone()
        _rotate(z, extra)
        for g, h in expected:
            i, j = roots[g], roots[h]
            torch.testing.assert_close(z[i], (before[i] + before[j]) * 2 ** -.5)
            torch.testing.assert_close(z[j], (before[i] - before[j]) * 2 ** -.5)
            before[i], before[j] = z[i], z[j]
        assert torch.equal(z, before)
        torch.testing.assert_close(z @ z.T, x)
        matrix = x[:, :2] + 0.25
        projected = matrix.clone()
        _rotate(projected, old + extra)
        torch.testing.assert_close(z @ matrix, projected)
        _rotate(z, reversed(old + extra))
        torch.testing.assert_close(z, x)
    for order, sizes in (([0, 0], [2]), ([0, 1], [1])):
        try:
            _tree(order, sizes, "cuda")
        except ValueError:
            continue
        raise AssertionError("invalid root layout accepted")


def angle_plan(extra, wire):
    count = len(extra[0][0]) if extra else 0
    if (not isinstance(wire, torch.Tensor) or wire.device.type != "cpu" or wire.dtype != torch.uint8
            or wire.shape != ((count + 1) // 2,) or (count % 2 and wire[-1] >= 16)):
        raise ValueError("invalid packed detail angles")
    if not extra:
        return []
    (i, j, a, b), = extra
    k = torch.stack((wire & 15, wire >> 4), 1).flatten()[:count]
    theta = k.to(device=i.device, dtype=torch.float64)[:, None] * (torch.pi / 32)
    return [(i, j, theta.cos().to(a), b.sign() * theta.sin().to(b))]


def select_angles(extra, parts):
    if not extra:
        return torch.empty(0, dtype=torch.uint8), dict(angle_hist=[0] * 16, angle_before=0., angle_after=0.)
    (i, j, _, b), = extra
    x, y = (torch.cat([part[idx] for part in parts], 1).double() for idx in (i, j))
    left, right = x.square().sum(1), y.square().sum(1)
    cross = 2 * b[:, 0].sign() * (x * y).sum(1)
    phase = torch.arange(16, device=i.device, dtype=torch.float64) * (torch.pi / 16)
    gap = ((left - right)[:, None] * phase.cos() + cross[:, None] * phase.sin()).abs()
    # Use the exact 45-degree gap and preserve the old basis on ties.
    gap[:, 8] = cross.abs()
    best, k = gap.max(1)
    k[best == gap[:, 8]] = 8
    k = k.cpu()
    wire = k[::2].byte()
    wire[:len(k) // 2] |= k[1::2].byte() << 4
    return wire, dict(angle_hist=torch.bincount(k, minlength=16).tolist(),
                      angle_before=float((left + right - cross.abs()).clamp_min(0).sum() / 2),
                      angle_after=float((left + right - best).clamp_min(0).sum() / 2))


def check_angles():
    empty, _ = select_angles([], [])
    assert not angle_plan([], empty)
    k = torch.arange(16, device="cuda")
    theta = k.double() * (torch.pi / 32)
    sign = 1 - 2 * (k % 2)
    x = torch.stack((theta.cos(), theta.cos()), 1)
    y = torch.stack((sign * theta.sin(), sign * theta.sin()), 1)
    # Include zero, equal, opposite, unequal orthogonal and equal-energy orthogonal pairs.
    x = torch.cat((x, x.new_tensor([[0, 0], [1, 0], [1, 0], [2, 0], [1, 0]])))
    y = torch.cat((y, y.new_tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0, 1]])))
    z = torch.cat((x, y))

    def low(u, v):
        return torch.minimum(u.square().sum(1), v.square().sum(1))

    packed = [lo + 16 * (lo + 1) for lo in range(0, 16, 2)]
    for n, expected in ((1, [0]), (16, packed), (len(x), packed + [136, 8, 8])):
        i = torch.arange(n, device="cuda")
        s = (1 - 2 * (i % 2))[:, None]
        a = x.new_full((n, 1), 2 ** -.5)
        extra = [(i, i + len(x), a, a * s)]
        wire, stats = select_angles(extra, z.split(1, 1))
        assert wire.tolist() == expected
        assert stats["angle_after"] <= stats["angle_before"]
        plan = angle_plan(extra, wire)
        result = z.clone()
        _rotate(result, plan)
        direct = torch.stack([low(c*x[i] + s*d*y[i], s*d*x[i] - c*y[i])
                              for c, d in zip(theta.cos(), theta.sin(), strict=True)])
        torch.testing.assert_close(low(result[i], result[i + len(x)]), direct.min(0).values)
        torch.testing.assert_close(result.square().sum(), z.square().sum())
        _rotate(result, reversed(plan))
        torch.testing.assert_close(result, z)
    for bad in (wire[:-1], wire.long(), wire[None], wire.cuda(), wire + 16):
        try:
            angle_plan(extra, bad)
        except ValueError:
            continue
        raise AssertionError("invalid angle stream accepted")


def four_details(plan):
    if len(plan) < 2:
        return []
    left, right = plan[0][:2]
    halves = {i: (min(i, j), max(i, j)) for i, j in zip(left.tolist(), right.tolist(), strict=True)}
    left, right, weight, _ = plan[1]
    splits = {}
    for i, j in zip(left.tolist(), right.tolist(), strict=True):
        if j not in halves:
            continue
        a, b = halves[i], halves[j]
        splits[a + b if a < b else b + a] = (j, 1 if a < b else -1)
    matches = []
    # Translation preserves the canonical order. Consume each successor only once.
    for key in sorted(splits):
        other = tuple(x + 1 for x in key)
        if key in splits and other in splits:
            i, s = splits[key]
            j, t = splits.pop(other)
            matches.append((i, j, s * t))
    if not matches:
        return []
    i, j, signs = left.new_tensor(matches).T
    scale = weight.new_full((len(matches), 1), 2 ** -.5)
    return [(i, j, scale, scale * signs[:, None])]


def check_four_details():
    assert not four_details([])
    for order, sizes in (([0, 2, 4, 1, 3, 5], [3, 3]), ([0, 2, 4, 6, 1, 5, 3, 7], [4, 4])):
        assert not four_details(_tree(order, sizes, "cuda")[1])
    even = _tree([0, 2, 4, 6, 1, 3, 5, 7], [4, 4], "cuda")[1]
    (i, j, _, b), = four_details(even)
    assert i.tolist() == [4] and j.tolist() == [5] and b.item() > 0
    roots, plan = _tree([0, 3, 6, 9, 10, 7, 4, 1, 2, 5, 8, 11], [4, 4, 4], "cuda")
    extra = four_details(plan)
    (i, j, _, b), = extra
    assert i.tolist() == [6] and j.tolist() == [4] and b.item() < 0
    old = plan + aligned(plan, "aligned_pair")
    basis = torch.eye(12, device="cuda")
    z = basis.clone()
    _rotate(z, old)
    before = z.clone()
    _rotate(z, extra)
    for keep in (roots, plan[0][1], [8]):
        assert torch.equal(z[keep], before[keep])
    assert (z[4] @ basis.new_tensor(list(range(12)))).abs() < 1e-5
    torch.testing.assert_close(z @ z.T, basis)
    _rotate(z, reversed(old + extra))
    torch.testing.assert_close(z, basis)


def check_aligned():
    assert not aligned([], "aligned_tree")
    assert not aligned(_tree([0, 2, 1], [2, 1], "cuda")[1], "aligned_pair")
    roots, plan = _tree([0, 4, 5, 1, 2, 6, 3], [2, 2, 2, 1], "cuda")
    x = torch.arange(7, device="cuda").float()[:, None]
    original = x.clone()
    _rotate(original, plan)
    for mode, count in zip(ALIGNED, (1, 2), strict=True):
        extra = aligned(plan, mode)
        assert len(extra) == count
        z = original.clone()
        _rotate(z, extra)
        assert torch.equal(z[roots], original[roots])
        assert z[1].abs() < 1e-6
        if count == 2:
            assert z[6].abs() < 1e-6
        else:
            assert z[6] == original[6]
        torch.testing.assert_close(z.square().sum(), x.square().sum())
        _rotate(z, reversed(plan + extra))
        torch.testing.assert_close(z, x)


def partition(x, order, lengths):
    groups = lengths.tolist()
    indices = order.to(device=x.device, dtype=torch.long)
    while max(groups) > 2:
        sizes = torch.tensor(groups, device=x.device)
        ids = torch.repeat_interleave(sizes, output_size=len(indices))
        rows = x[indices]
        low = torch.segment_reduce(rows, "min", lengths=sizes)
        high = torch.segment_reduce(rows, "max", lengths=sizes)
        axis = (high - low).argmax(1)
        values = rows[torch.arange(len(rows), device=x.device), axis[ids]]
        sort = values.argsort(stable=True)
        indices = indices[sort[ids[sort].argsort(stable=True)]]
        children = []
        for size in groups:
            if size <= 2:
                children.append(size)
            else:
                left = 1 << ((size - 1).bit_length() - 1)
                children.extend((left, size - left))
        groups = children
    return indices.to(device="cpu", dtype=order.dtype)


def arrange(name, codes, h, order, sizes):
    if name not in PROFILES:
        raise ValueError("invalid pairing profile")
    if name != "same_token":
        sizes = sizes.new_tensor([len(order)])
    if name != "single_tree":
        x = torch.cat([z for k, v, _ in codes for z in (k, v)], 1) - h
        order = partition(x, order, sizes)
    return order, sizes


def energy(codes, roots, plan):
    x = torch.cat([z for k, v, _ in codes for z in (k, v)], 1)
    row_energy = x.square().sum(1)
    total = row_energy.sum().clamp_min(1e-12)
    row_energy[roots] = 0
    finest = float(row_energy[plan[0][1]].sum() / total) if plan else 0.
    return dict(detail_count=len(x) - len(roots), detail_fraction=float(row_energy.sum() / total),
                finest_fraction=finest, mean_abs=float(x.abs().mean()))


def check():
    x = torch.tensor([7., 1., 9., 3., 5., -2., -8., 1.], device="cuda")[:, None]
    order = torch.arange(8, dtype=torch.int16)
    sizes = torch.tensor([5, 3], dtype=torch.int16)
    perm = partition(x, order, sizes)
    assert perm.tolist() == [1, 3, 4, 0, 2, 6, 5, 7]
    assert torch.equal(partition(x * 0, order, sizes), order)
    assert torch.equal(partition(x, order, torch.ones_like(order)), order)
    for lengths in (sizes, sizes.new_tensor([len(x)])):
        perm = partition(x, order, lengths)
        roots, plan = _tree(perm.tolist(), lengths.tolist(), x.device)
        y = x.clone()
        _rotate(y, plan)
        assert len(roots) == len(lengths)
        torch.testing.assert_close(y.square().sum(), x.square().sum())
        data = energy([(y, y, None)], roots, plan)
        assert 0 <= data["finest_fraction"] <= data["detail_fraction"] + 1e-6
        assert abs(data["mean_abs"] - float(y.abs().mean())) < 1e-5
        _rotate(y, reversed(plan))
        torch.testing.assert_close(x, y)
