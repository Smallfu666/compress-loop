import math

import torch

from notes.lag_pq import pairing, pq
from notes.latent_residual.conditional import layout
from solutions.latent_residual import _rotate, _tree


def groups(order, sizes, tree, aligned):
    token = pairing.group_ids(order, sizes)
    protected = {r for i, j, _, _ in aligned for idx in (i, j) for r in idx.tolist()}
    lags = (1, 2, 4, 8)
    common = [[token[i - d] if i >= d else None for d in lags] for i in range(len(token))]
    counts = [1] * len(token)
    buckets = {}
    for left, right, _, _ in tree:
        for i, j in zip(left.tolist(), right.tolist(), strict=True):
            p, q = counts[i], counts[j]
            if j not in protected:
                for lag, a, b in zip(lags, common[i], common[j], strict=True):
                    if a is None or b is None:
                        break
                    if a != b:
                        key = lag, min(a, b), max(a, b)
                        z = math.copysign(math.sqrt(p * q / (p + q)), b - a)
                        buckets.setdefault(key, []).append((j, z))
                        break
            # Even excluded children determine whether later contrasts are pure.
            counts[i] += q
            common[i] = [a if a == b else None for a, b in zip(common[i], common[j], strict=True)]
    return [sorted(rows) for rows in buckets.values() if len({token[i] for i, _ in rows}) >= 2]


def reduce_groups(buckets, device):
    levels = []
    for nodes in buckets:
        depth = 0
        while len(nodes) > 1:
            if depth == len(levels):
                levels.append([])
            parents = []
            for (i, x), (j, y) in zip(nodes[::2], nodes[1::2]):
                norm = math.hypot(x, y)
                levels[depth].append((i, j, x / norm, y / norm))
                parents.append((i, norm))
            nodes = parents + nodes[2 * len(parents):]
            depth += 1
    result = []
    for level in levels:
        i, j, a, b = (torch.tensor(col, device=device) for col in zip(*level))
        result.append((i, j, a[:, None], b[:, None]))
    return result


def plan(order, sizes, tree, aligned):
    buckets = groups(order.tolist(), sizes.tolist(), tree, aligned)
    extra = reduce_groups(buckets, tree[0][0].device) if buckets else []
    return extra, dict(lag_groups=len(buckets), lag_rows=sum(map(len, buckets)),
                       lag_rotations=sum(len(i) for i, _, _, _ in extra))


def diagnostic(z, order, sizes, tree, cross, scales):
    aligned = pairing.aligned(tree, "aligned_pair")
    buckets = groups(order.tolist(), sizes.tolist(), tree, aligned)
    if not buckets:
        return {}
    indices = [i for group in buckets for i, _ in group]
    pivot = [group[0][0] for group in buckets]
    step_v, weights, _, step_k = scales
    weights = weights.to(z.device)
    # Aligned outputs never enter these buckets. z already contains the tree details.
    result = {}
    for mode in ("plain", "signed", "sham"):
        x = z.clone()
        if mode != "plain":
            if mode == "sham":
                # Flip alternating input orientations without changing the supports.
                x[[i for group in buckets for i, _ in group[1::2]]] *= -1
            _rotate(x, reduce_groups(buckets, z.device))
        energy = x[pivot].square().sum()
        parts = x[indices].split(1536, 1)
        codes = [(part[:, :1024], part[:, 1024:], c) for part, c in zip(parts, cross, strict=True)]
        k = torch.cat([part[:, :1024] for part in parts], 1) * weights
        received = ((k / step_k).round() * step_k / weights).view(len(indices), 2, 1024)
        v = pq._innovations(codes, received)
        stats = dict(energy=float(energy))
        for name, target, step in (("k", k, step_k), ("v", v, step_v)):
            q = (target / step).round()
            stats[name + "_sse"] = float((target - step * q).square().sum())
            stats[name + "_nnz"] = int(q.count_nonzero())
        result[mode] = stats
    return result


def check():
    def inspect(tokens):
        order, sizes = layout(torch.tensor(tokens), 1)
        roots, tree = _tree(order.tolist(), sizes.tolist(), "cuda")
        aligned = pairing.aligned(tree, "aligned_pair")
        extra, stats = plan(order, sizes, tree, aligned)
        rows = {r for i, j, _, _ in extra for t in (i, j) for r in t.tolist()}
        assert len(rows) == stats["lag_rows"] == stats["lag_groups"] + stats["lag_rotations"]
        assert rows.isdisjoint(roots.tolist())
        assert all(rows.isdisjoint(idx.tolist()) for i, j, _, _ in aligned for idx in (i, j))
        eye = torch.eye(len(tokens), device="cuda")
        x = eye.clone()
        _rotate(x, tree + aligned + extra)
        torch.testing.assert_close(x @ x.T, eye)
        _rotate(x, reversed(tree + aligned + extra))
        torch.testing.assert_close(x, eye)
        return rows

    assert not inspect([4]) and not inspect([1] * 9)
    assert not inspect([1, 2, 3, 1, 2, 3])
    # Separate occurrences by unique spacers so no two detail pairs align.
    assert inspect([7, 1, 3, 10, 8, 65537, 3, 11, 9, 1, 4, 12, 13, 65537, 4, 14]) == {6, 14}
    for weights in ((1., 1., 1., 1.), (-1., 2., -3., 4., -5.)):
        rotations = reduce_groups([list(enumerate(weights))], "cuda")
        x = torch.tensor(weights, device="cuda")[:, None]
        y = x.clone()
        _rotate(y, rotations)
        assert abs(y[0].item() - math.hypot(*weights)) < 1e-5 and y[1:].abs().max() < 1e-5
        _rotate(y, reversed(rotations))
        torch.testing.assert_close(y, x)
    for values, count, gain in (([.6] * 4, 1, .6), ([1., 0.], 2, 2 * math.sqrt(2) - 3)):
        x = torch.tensor(values, device="cuda")[:, None]
        old = (x - x.round()).square().sum()
        _rotate(x, reduce_groups([[(i, 1.) for i in range(len(x))]], "cuda"))
        assert x.round().count_nonzero() == count
        assert abs(float(old - (x - x.round()).square().sum()) - gain) < 1e-5
