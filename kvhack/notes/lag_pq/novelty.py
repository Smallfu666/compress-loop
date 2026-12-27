import math

import torch

from notes.lag_pq import pairing, v_factor
from notes.latent_residual.conditional import layout
from solutions.latent_residual import _rotate, _tree


def buckets(group):
    labels = [0] * len(group)
    for level, width in enumerate((1, 2, 4), 1):
        seen = set()
        for end in range(width, len(group) + 1):
            key = tuple(group[end - width:end])
            if key in seen:
                labels[end - 1] = level
            seen.add(key)
    return labels


def basis(order, sizes):
    # _tree has validated the permutation and the positive group lengths.
    if any(t.dtype != torch.int16 or t.ndim != 1 or t.device.type != "cpu" for t in (order, sizes)):
        raise ValueError("invalid recurrence layout")
    labels = buckets(pairing.group_ids(order.tolist(), sizes.tolist()))
    counts = [labels.count(i) for i in range(4)]
    table = torch.zeros(4, 3)
    for j in range(1, 4):
        a, b = sum(counts[:j]), counts[j]
        if a and b:
            table[j, j - 1] = math.sqrt(a / (b * (a + b)))
            table[:j, j - 1] = -math.sqrt(b / (a * (a + b)))
    return table[torch.tensor(labels)].cuda(), counts


def decode(code, step, features, counts):
    if (not isinstance(code, torch.Tensor) or code.device.type != "cpu" or code.dtype != torch.int8
            or code.shape != (3, 1024) or not code.is_contiguous() or (code == -128).any()
            or any(not n and code[i].any() for i, n in enumerate(counts[1:]))
            or not isinstance(step, float) or not 0 < step < math.inf):
        raise ValueError("invalid recurrence coefficients")
    change = features @ (code.cuda().float() * (step / 4))
    if not torch.isfinite(change).all():
        raise ValueError("nonfinite recurrence update")
    return change


def apply(z, code, step, order, sizes, plan):
    features, counts = basis(order, sizes)
    _rotate(features, plan)
    change = decode(code, step, features, counts)
    z.view(-1, 2, 1536)[:, :, 1024:].add_(change.view(-1, 2, 512))


def extend(header, data, groups, target, coarse, limit, stats, plan):
    symbols, extra = data
    m = len(target)
    features, counts = basis(*header[2:])
    shifted = features.roll(m // 2, 0)
    _rotate(features, plan)
    _rotate(shifted, plan)
    error = target - coarse
    before = (target.double() - coarse.double()).square().sum(1)
    total = float(before.sum())
    if not math.isfinite(total):
        raise ValueError("nonfinite V innovation error")
    projection = features.T @ error
    step = extra[0]
    q = (projection / (step / 4)).round()
    code = q.clamp(-127, 127).to(device="cpu", dtype=torch.int8).contiguous()
    rank = sum(n > 0 for n in counts[1:])
    size = v_factor.reserved_size(header, data, groups, m, code)
    stats.update(bucket_counts=counts, factor_capacity=rank, factor_rank=0, factor_before=total,
                 factor_after=total, factor_bytes=0, factor_worse=0, factor_clips=0, changed_rows=0,
                 reserved_size=0, contrast_nonzero=0, projection=float(projection.double().square().sum()),
                 shifted_projection=float((shifted.T @ error).double().square().sum()))
    if size > limit or not code.any():
        return data
    new = coarse + decode(code, step, features, counts)
    after = (target.double() - new.double()).square().sum(1)
    if after.sum() >= total:
        return data
    stats.update(factor_rank=rank, factor_after=float(after.sum()), factor_bytes=code.nbytes,
                 factor_worse=int((after > before).sum()), factor_clips=int((q.abs() > 127).sum()),
                 changed_rows=int((new != coarse).any(1).sum()), reserved_size=size,
                 contrast_nonzero=int(code.count_nonzero()))
    return symbols, (*extra, code)


def check():
    assert buckets([7] * 5) == [0, 1, 2, 2, 3]
    assert buckets([3, 7, 3, 7]) == [0, 0, 1, 2]
    for ids in ([1], [1, 65537, 2], [1, 65537, 1], [7] * 9, [1, 2, 3] * 5):
        m = len(ids)
        order, sizes = layout(torch.tensor(ids), 1)
        _, plan = _tree(order.tolist(), sizes.tolist(), "cuda")
        plan.extend(pairing.aligned(plan, "aligned_pair"))
        u, counts = basis(order, sizes)
        assert counts == [buckets(ids).count(j) for j in range(4)]
        torch.testing.assert_close(u.sum(0), u.new_zeros(3))
        torch.testing.assert_close(u.T @ u, torch.diag(u.new_tensor([n > 0 for n in counts[1:]])))
        target = u.new_full((m, 1024), .125)
        _rotate(target, plan)
        header = None, None, order, sizes
        data = {}, (1., None, {}, 1.)
        stats = {}
        zero = torch.zeros_like(target)
        assert extend(header, data, m, target, zero, 100000, stats, plan) is data
    _rotate(u, plan)
    target[:, 0] = u[:, 0]
    target[:, 512] = -u[:, 2]
    assert extend(header, data, m, target, zero, 0, stats, plan) is data
    _, extra = extend(header, data, m, target, zero, 100000, stats, plan)
    code = extra[4]
    assert stats["factor_rank"] == 3 and stats["contrast_nonzero"] == 2
    z = u.new_zeros(m, 3072)
    apply(z, code, 1., order, sizes, plan)
    assert not z.view(m, 2, 1536)[:, :, :1024].any()
    torch.testing.assert_close(z[:, 1024], u[:, 0])
    torch.testing.assert_close(z[:, 2560], -u[:, 2])
    try:
        decode(code, 1., u, [m, 0, 0, 0])
    except ValueError:
        pass
    else:
        raise AssertionError("nonzero padding for an absent class")
    for bad in (code[:-1], code.int(), torch.full_like(code, -128), code.T.contiguous().T):
        try:
            decode(bad, 1., u, counts)
        except ValueError:
            continue
        raise AssertionError("invalid recurrence coefficients accepted")
    for perm, lengths in ((order * 0, sizes), (order, sizes[:-1]), (order, sizes * 0)):
        try:
            _tree(perm.tolist(), lengths.tolist(), "cuda")
        except ValueError:
            continue
        raise AssertionError("invalid token layout accepted")
