"""Spend remaining bytes on a second omitted group inside contrasting contexts."""

import torch

from notes.lag_pq import omitted_side, response, side


def _priority(tokens):
    priority = {}
    for c in (4, 2):
        for w in (1, 2, 4, 8):
            buckets = {}
            for i in range(c, len(tokens) - 64 - w + 1):
                key = (*tokens[i-c:i], *tokens[i+w:i+w+c])
                buckets.setdefault(key, []).append(i)
            for starts in buckets.values():
                if starts[-1] - starts[0] < w:
                    continue
                for j in range(w):
                    # On each side the first differing witness is either the extreme or its first alternative.
                    for order in (starts, starts[::-1]):
                        first = order[0] + j
                        other = None
                        for start in order:
                            pos = start + j
                            if tokens[pos] != tokens[first]:
                                witness = first
                                if other is None:
                                    other = pos
                            else:
                                witness = other
                            if witness is not None and abs(pos - witness) >= w:
                                priority.setdefault(pos - 1, (-c, w))
    return priority


def extend(frozen, basis, original, cache, first, limit, tokens, stats):
    n = cache[0][0].size(2)
    if len(tokens) != n:
        raise ValueError("misaligned prefix")
    ids, data = first[2]
    priority = _priority(tokens)
    rows = [row for row in (ids // 4).tolist() if row in priority]
    stats["flank_eligible"] = len(rows)
    if not rows or omitted_side._allocate(first, ids[:1], data[:1], limit) is first:
        return first
    mask = first[0][1][0]
    omitted_side.apply(frozen, basis, cache, mask, first[2])
    keep = side._mask(mask, n - 1)[:-64]
    keep[ids.long() // 4, ids.long() % 4] = True
    rot = omitted_side._rotation(frozen, n)
    proposals = [omitted_side._propose(frozen, rot, group, original, cache, False, False)
                 for group in omitted_side._groups(basis)]
    gains = torch.stack([p[0] for p in proposals], 1).cpu()
    if not torch.isfinite(gains).all():
        raise ValueError("nonfinite flank gain")
    best, group = gains.masked_fill(keep, 0).max(1)
    values = best.tolist()
    rows = sorted((i for i in rows if values[i] > 0), key=lambda i: (priority[i], -values[i], i))
    if not rows:
        return first
    rows = torch.tensor(rows)
    codes = torch.stack([p[1] for p in proposals], 1).cpu()[rows, group[rows]]
    result = omitted_side._allocate(first, (4 * rows + group[rows]).int(), codes, limit)
    count = len(result[3][0])
    stats.update(flank_rows=count, flank_gain=float(best[rows[:count]].sum()))
    return result


def check(frozen):
    for prefix in ([1, 2, 3, 4, 5, 1, 2, 65539, 4, 5], [1, 2, 3, 4, 5] * 4,
                   [1, 2, 3, 4, 5, 1, 2, 6, 4, 7], [1] * 20, [1, 1, 2, 1, 1] * 5 + [1, 1, 3],
                   [1, 2, 3, 4, 0, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9]):
        tokens = prefix + [0] * 64
        expected = {}
        for c in (2, 4):
            for w in (1, 2, 4, 8):
                for i in range(c, len(prefix) - w + 1):
                    for k in range(i + w, len(prefix) - w + 1):
                        if tokens[i-c:i] != tokens[k-c:k] or tokens[i+w:i+w+c] != tokens[k+w:k+w+c]:
                            continue
                        for j in range(w):
                            if tokens[i+j] != tokens[k+j]:
                                for pos in (i+j, k+j):
                                    expected[pos-1] = min(expected.get(pos-1, (0, 0)), (-c, w))
        assert _priority(tokens) == expected

    n = 197
    tokens = [1, 2, 3, 4, 5, 1, 2, 65539, 4, 5] + list(range(10, n))
    assert _priority(tokens) == {1: (-2, 1), 6: (-2, 1)}
    k = torch.zeros(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    v[0, 0, 2, :2] = v.new_tensor([4, 1])
    basis = k.new_zeros(384, 128, dtype=torch.float32)
    basis[0, 0] = 1
    basis[96, :2] = 1
    groups = [(8, None, None, basis)]
    mask = torch.zeros(n // 2, dtype=torch.uint8)
    packet = ((None, (mask,)), None)
    original, cache = [(k, v)], [(k, k.clone())]
    stats = {}
    first = omitted_side.repair(frozen, groups, original, cache, packet, 8192, stats)
    assert first[2][0].tolist() == [4]
    assert extend(frozen, groups, original, cache, first, response._size(first), tokens, stats) is first
    assert extend(frozen, groups, original, cache, first, 8192, list(range(n)), stats) is first
    result = extend(frozen, groups, original, cache, first, 8192, tokens, stats)
    assert result[3][0].tolist() == [5] and stats["flank_gain"] == .5
    assert cache[0][1][0, 0, 2, :2].tolist() == [4., 0.]
    for bad in (first[2], (result[3][0] + 4, result[3][1])):
        try:
            omitted_side.apply(frozen, groups, cache, mask, bad, previous=first[2][0])
        except ValueError:
            continue
        raise AssertionError("accepted invalid second group")
    omitted_side.apply(frozen, groups, cache, mask, result[3], previous=first[2][0])
    assert cache[0][1][0, 0, 2, :2].tolist() == [4.5, .5]
