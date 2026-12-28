"""Refit only the FP16 scales of an omitted_side packet for point and pooled reads."""

import torch

from notes.lag_pq import disjoint_side, omitted_side as side


def _directions(frozen, basis, n, ids, data):
    bits = ((data[:, 2:, None] >> torch.arange(8, dtype=torch.uint8)) & 1).flatten(1)
    signs = torch.where(bits.bool(), 1., -1.).cuda()
    rot = side._rotation(frozen, n)
    directions = {}
    for group, entries in enumerate(side._groups(basis)):
        take = ids % 4 == group
        dense = signs.new_zeros(n - 65, 96)
        dense[(ids[take].long() // 4).cuda()] = signs[take]
        for entry in entries:
            key = entry[0]
            u = side._direction(frozen, rot, dense, entry)
            # A physical head can straddle groups. Each row has at most one group.
            directions[key] = directions[key] + u if key in directions else u
    return directions


def _blocks(x):
    return torch.nn.functional.pad(x, (0, 0, 0, -len(x) % 8)).reshape(-1, 8, x.size(1))


def _proposal(streams, old, m):
    norm = torch.zeros_like(old)
    rhs = torch.zeros_like(old)
    gram = old.new_zeros(len(m), 8, 8)
    for kind, target, base, direction in streams:
        u = _blocks(direction.double())
        residual = _blocks(target.double() - base.double())
        norm += u.square().sum(2)
        rhs += (u * residual).sum(2)
        if kind:
            gram += (u @ u.transpose(1, 2)) / m[:, :, None]
            rhs += (u * residual.sum(1, keepdim=True)).sum(2) / m
    gram.diagonal(dim1=1, dim2=2).add_(norm.masked_fill(norm == 0, 1))
    proposal = torch.linalg.solve(gram, rhs.unsqueeze(2)).squeeze(2)
    return torch.where(norm > 0, proposal, old)


def _loss(streams, scales, m):
    point = scales.new_zeros(len(m), 8, 2)
    pool = scales.new_zeros(len(m))
    for kind, target, base, u in streams:
        step = scales.flatten()[:len(u), None].float()
        updated = (base.float() + step * u).bfloat16()
        error = _blocks(target.double() - updated.double())
        touched = _blocks(u).ne(0).any(2)
        point[:, :, kind] += error.square().sum(2) * touched
        if kind:
            pool += error.sum(1).square().sum(1) / m[:, 0] * touched.any(1)
    return point, pool


def _fit(streams, scale, stats):
    old = _blocks(scale.double()[:, None]).squeeze(2)
    m = _blocks(torch.ones_like(scale)[:, None]).double().sum(1)
    proposal = _proposal(streams, old, m)
    inner, _ = _loss(streams, torch.zeros_like(old), m)
    initial, pooled = _loss(streams, old, m)
    point, pool, chosen = initial, pooled, old
    taken = torch.zeros(len(m), dtype=torch.bool, device=old.device)
    for fraction in (1., .5, .25, .125):
        trial = (old + fraction * (proposal - old)).half().double()
        valid = (old == 0) | (torch.isfinite(trial) & (trial > 0))
        trial = torch.where(valid, trial, old)
        loss, mean = _loss(streams, trial, m)
        safe = (loss <= 1.01 * initial).all(2) & ((old == 0) | (loss.sum(2) < inner.sum(2)))
        gain = (initial - loss).sum((1, 2)) + (pooled - mean)
        take = ~taken & (valid & safe).all(1) & (gain > 0)
        chosen = torch.where(take[:, None], trial, chosen)
        point = torch.where(take[:, None, None], loss, point)
        pool = torch.where(take, mean, pool)
        taken |= take
    assert (point <= 1.01 * initial).all()
    stats.update(pool_blocks=int(taken.sum()), pool_changes=int((chosen != old).sum()),
                 point_before=float(initial.sum()), point_after=float(point.sum()),
                 pool_before=float(pooled.sum()), pool_after=float(pool.sum()))
    return chosen.flatten()[:len(scale)].half()


def refit(frozen, basis, original, cache, packet, stats):
    size, digest = disjoint_side._fingerprint(packet)
    stats.update(first_wire=size, first_sha256=digest, pooled_sha256=digest,
                 pool_changes=0, pool_blocks=0, point_before=0., point_after=0.,
                 pool_before=0., pool_after=0., original_after=stats["side_after"])
    if len(packet) == 2:
        return packet
    ids, data = packet[2]
    n = cache[0][0].size(2)
    rows = ids.long() // 4
    scales = torch.zeros(n - 65, dtype=torch.float16)
    scales[rows] = data[:, :2].contiguous().view(torch.float16).flatten()
    if not (torch.isfinite(scales[rows]) & (scales[rows] > 0)).all():
        raise ValueError("invalid pooled input scale")
    directions = _directions(frozen, basis, n, ids, data)
    streams = [(key[1], side._middle(original, key), side._middle(cache, key), u)
               for key, u in directions.items()]
    fitted = _fit(streams, scales.cuda(), stats)
    new = data.clone()
    new[:, :2] = fitted.cpu()[rows].view(torch.uint8).reshape(-1, 2)
    result = (*packet[:2], (ids, new))
    length, sha = disjoint_side._fingerprint(result)
    assert length == size and torch.equal(data[:, 2:], new[:, 2:])
    restored = new.clone()
    restored[:, :2] = data[:, :2]
    assert disjoint_side._fingerprint((*result[:2], (result[2][0], restored))) == (size, digest)
    assert int((data != new).any(1).sum()) == stats["pool_changes"]
    assert (sha != digest) == bool(stats["pool_changes"])
    heads = [((base.float() + fitted.float()[:, None] * u).bfloat16() != base).any()
             for _, _, base, u in streams]
    stats.update(pooled_sha256=sha, side_heads=int(torch.stack(heads).sum()),
                 side_after=stats["side_after"] + (stats["point_after"] - stats["point_before"]))
    return result


def check(frozen):
    base = torch.zeros(11, 2, device="cuda", dtype=torch.bfloat16)
    target = base.clone()
    target[:, 0] = 1
    u = base.float()
    u[[0, 8], 0] = 1
    scale = u[:, 0].half()
    streams = [(1, target, base, u)]
    old = _blocks(scale.double()[:, None]).squeeze(2)
    m = old.new_tensor([[8.], [3.]])
    proposal = _proposal(streams, old, m)
    torch.testing.assert_close(proposal[:, 0], old.new_tensor([16 / 9, 1.5]))
    stats = {}
    assert torch.equal(_fit(streams, scale, stats), scale) and stats["pool_changes"] == 0
    target[[0, 8], 1] = 10
    scale[8] = .875
    result = _fit(streams, scale, stats)
    assert torch.equal(result[[0, 8]], proposal[:, 0].half()) and stats["pool_blocks"] == 2
    assert stats["point_after"] > stats["point_before"] and stats["pool_after"] < stats["pool_before"]
    assert torch.equal(_fit([(0, target, base, u)], scale, stats), u[:, 0].half())
    assert torch.equal(_fit([(1, target, base, u * 0)], scale, stats), scale)
    # One V head spans the first two 96-coordinate groups.
    matrix = torch.zeros(192, 128, device="cuda")
    matrix[0, 0] = matrix[96, 0] = 1
    basis = [(8, None, None, matrix), (9, None, None, matrix * 0)]
    ids = torch.tensor([0, 5], dtype=torch.int32)
    data = torch.full((2, 14), 255, dtype=torch.uint8)
    data[:, :2] = torch.ones(2, 1, dtype=torch.float16).view(torch.uint8)
    blank = torch.zeros(1, 8, 196, 128, dtype=torch.bfloat16, device="cuda")
    truth = blank.clone()
    truth[0, 0, 1:9, 0] = 1
    truth[0, 0, 1:3, 1] = 10
    mask = torch.zeros(98, dtype=torch.uint8)
    packet = ((None, (mask,)), None, (ids, data))
    stats = dict(side_after=206.)
    args = frozen, basis, [(blank, truth)], [(blank, blank)], packet, stats
    updated = refit(*args)
    assert stats["pool_changes"] == 2
    assert stats["pool_before"] == (6**2 + 20**2) / 8
    (_, restored), = side.apply(frozen, basis, [(blank, blank.clone())], mask, updated[2])
    assert (truth.double() - restored.double()).square().sum() == stats["side_after"]
    data[0, :2] = 0
    try:
        refit(*args)
    except ValueError:
        return
    raise AssertionError("accepted invalid scale")
