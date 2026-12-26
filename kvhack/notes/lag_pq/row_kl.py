"""Sparse key signs from the gradient of causal attention KL gain."""
import math

import torch

from notes.lag_pq import joint, response, signs


EMPTY = dict(row_count=0, row_shortlist=0, row_heads=0, row_different=0, row_bound=0.,
             row_before=[0.] * 3, row_after=[0.] * 3)


def _probes(query, n, times):
    # Keep the four query heads for each time together before splitting the window.
    q = query[0, :, -64:].reshape(8, 4, 64, 128).transpose(1, 2)[:, :times]
    positions = torch.arange(n - 64, n - 64 + times, device=q.device).repeat_interleave(4)
    return q.flatten(1, 2).double() * (128 ** -.5), torch.arange(n, device=q.device) > positions[:, None]


def _logs(k, q, future):
    return (q @ k[0].double().mT).masked_fill_(future, -torch.inf).log_softmax(-1)


def _proposal(p, r, q, x, error):
    g = (p - r).mT @ q
    b = torch.where(g >= 0, 1., -1.).double()
    u = q @ b.mT
    h = (r * u.square()).sum(1)
    # For |u * scale| <= 1, exp(x) - 1 - x <= (e - 2) * x**2.
    scale = g.abs().sum(-1) / (2 * (math.e - 2) * h)
    scale = torch.minimum(scale, u.abs().amax(1).reciprocal())
    scale = torch.minimum(scale, (b * error).mean(-1)).half()
    valid = (h > 0) & (scale > 0) & scale.isfinite()
    vector = b.float() * scale.masked_fill(~valid, 0).float().unsqueeze(-1)
    delta = (x.float() + vector).bfloat16().double() - x.double()
    shift = q @ delta.mT
    valid &= (shift.abs().amax(1) <= 1) & ((delta * (2 * error - delta)).sum(-1) > 0)
    gain = joint._bound(p, r, shift)
    return gain.masked_fill(~valid | (gain <= 1e-12), 0), vector


def _fit(src, dst, query, room):
    rows = slice(1, -signs.DISTANT_TAIL)
    q, future = _probes(query, src.size(2), 32)
    p, r = (_logs(k, q, future)[:, :, rows].exp() for k in (src, dst))
    x = dst[0, :, rows]
    error = src[0, :, rows].double() - x.double()
    gain, vector = _proposal(p, r, q, x, error)
    gain = gain.flatten()
    top = gain.argsort(descending=True, stable=True)[:room]
    moves = vector.view(-1, 128)[top]
    different = ((moves >= 0) != (error.reshape(-1, 128)[top] >= 0)).any(1)
    return top, gain[top], moves, different


def _measure(src, dst, query, ids, vectors, m):
    q, future = _probes(query, src.size(2), 64)
    trial = dst.clone()
    trial[0, ids // m % 8, 1 + ids % m] += vectors
    truth = _logs(src, q, future)
    p = truth.exp()

    def loss(k):
        kl = (p * (truth - _logs(k, q, future)).masked_fill_(future, 0)).sum(-1)
        return torch.stack([part.sum(1) for part in kl.split((128, 64, 64), 1)], 1)

    before, after = loss(dst), loss(trial)
    shift = q[:, 128:192] @ (trial[0].double() - dst[0].double()).mT
    take = (shift.abs().amax((1, 2)) <= 1) & ((before[:, 1] - after[:, 1]) > 1e-10)
    return before, after, take


def repair(kv, decoded, queries, packet, limit, stats):
    stats.update(EMPTY)
    m = kv[0][0].size(2) - 1 - signs.DISTANT_TAIL
    room = (limit - response._size(packet)) // 22
    if m <= 0 or room < 1:
        return packet
    layers = [(a[0], b[0], q) for a, b, q in zip(kv, decoded, queries, strict=True)]
    parts = [_fit(*layer, room) for layer in layers]
    indices, scores, moves, changed = (torch.stack(col) for col in zip(*parts, strict=True))
    scores = scores.flatten()
    rank = scores.argsort(descending=True, stable=True)[:room]
    rank = rank[scores[rank] > 0]
    if not len(rank):
        return packet
    ids = (indices.flatten()[rank] + rank // indices.size(1) * (8 * m)).int().cpu()
    vectors = moves.view(-1, 128)[rank]
    data = signs.pack(vectors)
    assert torch.equal(signs.unpack(data), vectors)

    def wire(sel):
        return (*packet, (ids[sel].clone(), data[sel].clone()))

    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if response._size(wire(slice(mid))) <= limit:
            lo = mid
        else:
            hi = mid - 1
    if not lo:
        return packet
    stats.update(row_shortlist=lo)
    head = ids[:lo].long() // m
    order = head.argsort()
    counts = torch.bincount(head // 8, minlength=len(layers)).tolist()
    rows = ids[:lo][order].long().cuda().split(counts)
    steps = vectors[order.cuda()].split(counts)
    metrics = [_measure(*layer, idx, delta, m) for layer, idx, delta in zip(layers, rows, steps, strict=True)]
    before, after, take = (torch.cat(col) for col in zip(*metrics, strict=True))
    assert torch.isfinite(before).all() and torch.isfinite(after).all()
    keep = take.cpu()[head]
    chosen = rank[:lo][keep.cuda()]
    bound = scores[chosen].sum()
    gain = (before - after)[take].sum(0)
    assert gain[0] + 1e-8 >= bound
    total = before.sum(0)
    stats.update(row_count=len(chosen), row_heads=len(head[keep].unique()),
                 row_different=int(changed.flatten()[chosen].sum()), row_bound=float(bound),
                 row_before=total.tolist(), row_after=(total - gain).tolist())
    if not len(chosen):
        return packet
    result = wire(keep.nonzero().flatten())
    assert response._size(result) <= limit
    return result


def check():
    signs.check()
    p = torch.tensor([[[.6, .4]]], device="cuda", dtype=torch.float64)
    r = torch.full_like(p, .5)
    d = p.new_tensor([[[.65, -.65]]])

    def gain(shift):
        return (p * ((r.log() + shift).log_softmax(-1) - r.log())).sum()

    assert (p*d - (r*d.expm1()).log1p() > 0).all() and gain(d) < 0
    exact = (p * d).sum() - (r * d.expm1()).sum().log1p()
    torch.testing.assert_close(gain(d), exact)
    assert joint._bound(p, r, d).sum() <= exact
    eps = 1e-5
    derivative = (gain(eps*d) - gain(-eps*d)) / (2*eps)
    torch.testing.assert_close(derivative, ((p-r)*d).sum())
    q = torch.ones(1, 1, 128, device="cuda", dtype=torch.float64) / 128
    x = torch.zeros(1, 2, 128, device="cuda", dtype=torch.bfloat16)
    error = torch.ones_like(x, dtype=torch.float64) * 64
    bound, step = _proposal(r, r.new_tensor([[[.01, .99]]]), q, x, error)
    assert 0 < bound[0, 0] and step[0, 0].max() == 1 and not bound[0, 1]
    assert not _proposal(p, p, q, x, error)[0].any()

    k = torch.zeros(1, 8, 448, 128, device="cuda", dtype=torch.bfloat16)
    target = k.clone()
    target[0, 3, 1:3] = .0625
    query = k.new_ones(1, 32, 64, 128)
    packet, stats = (None, None), {}
    src, dst = [(target, k)], [(k, k)]
    assert repair(src, dst, [query], packet, 1, stats) is packet
    assert repair(dst, dst, [query], packet, 8192, stats) is packet
    result = repair(src, dst, [query], packet, 8192, stats)
    assert sorted(result[2][0].tolist()) == [384, 385] and stats["row_heads"] == 1
    assert stats["row_before"][0] - stats["row_after"][0] >= stats["row_bound"] > 0
    new, v = signs.apply([(k.clone(), k)], result[2], distant_keys=True)[0]
    assert torch.equal(v, k) and torch.equal(new[:, :, :1], k[:, :, :1])
    assert torch.equal(new[:, :, 3:], k[:, :, 3:]) and (new[0, 3, 1:3] > 0).all()
    target[:, :, -1] = 128
    query[:, :, 48:] = 0
    same = repair(src, dst, [query], packet, 8192, stats)
    torch.testing.assert_close(same[2], result[2], rtol=0, atol=0)
    assert stats["row_before"][2] == stats["row_after"][2] == 0
    query[:, :, 32:48] = 0
    stats = EMPTY.copy()
    assert repair(src, dst, [query], packet, 8192, stats) is packet
    assert stats["row_shortlist"] == 2 and not stats["row_count"]
