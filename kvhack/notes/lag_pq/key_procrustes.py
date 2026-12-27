import hashlib
import io

import torch

from notes.lag_pq import response


def _unit(q):
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1)


def _fit(x, y):
    c = x.mT @ y
    # Row j holds (C - Cᵀ)e_j, transposed. The second plane axis uses the received integers.
    skew = c.mT - c
    scale = skew.abs().amax(-1, keepdim=True)
    q = (7 * skew / scale.masked_fill(scale == 0, 1)).round()
    u = _unit(q)
    a = c.diagonal(dim1=1, dim2=2) + ((u @ c) * u).sum(-1)
    b = (u * skew).sum(-1)
    t = torch.where(a > 0, b / (a + torch.hypot(a, b)), 0.).half().double()
    gain = 4 * t * (b - t * a) / (1 + t.square())
    best, pivot = gain.max(-1)
    heads = torch.arange(len(x), device=x.device)
    return pivot, q[heads, pivot], torch.where(best > 0, t[heads, pivot], 0.)


def _rotate(old, pivot, q, t):
    x = old.double()
    u = _unit(q)[:, None]
    index = pivot[:, None, None].expand(-1, x.size(1), 1)
    xp = x.gather(2, index)
    xu = (x * u).sum(-1, keepdim=True)
    t = t[:, None, None]
    s = 2 * t / (1 + t.square())
    delta = -s * (xp + t * xu) * u
    delta.scatter_(2, index, s * (xu - t * xp))
    return torch.where(delta == 0, old, (x + delta).bfloat16())


def _metrics(error):
    middle = error[:, 1:-64].square().sum((1, 2))
    norms = (error - error.mean(1, keepdim=True)).square().sum(-1)
    bound = norms.topk(2).values.sqrt().sum(1)
    return torch.stack((middle, norms.sum(1), bound), 1)


def _admit(before, after):
    return (after[:, :2] < before[:, :2]).all(1) & (after[:, 2] <= before[:, 2])


def _pack(ids, pivot, q, t):
    bits = (q + 7).byte()
    packed = bits[:, ::2] | (bits[:, 1::2] << 4)
    return torch.cat((ids[:, None].byte(), (ids[:, None] >> 8).byte(), pivot[:, None].byte(),
                      packed, t.half().contiguous().view(torch.uint8).view(-1, 2)), 1)


def _unpack(code, count):
    if (not isinstance(code, torch.Tensor) or code.device.type != "cpu" or code.dtype != torch.uint8
            or code.ndim != 2 or not 0 < len(code) <= count or code.size(1) != 69 or not code.is_contiguous()):
        raise ValueError("invalid K plane payload")
    ids = code[:, 0].long() + 256 * code[:, 1].long()
    pivot = code[:, 2].long()
    bits = code[:, 3:67]
    q = torch.stack((bits & 15, bits >> 4), -1).flatten(1).double() - 7
    t = code[:, 67:].flatten().clone().view(torch.float16).double()
    if (ids.max() >= count or len(ids.unique()) != len(ids) or pivot.max() >= 128 or q.max() > 7
            or q.gather(1, pivot[:, None]).any() or (q.abs().amax(1) != 7).any()
            or not torch.isfinite(t).all() or (t.abs() > 1).any() or (t == 0).any()):
        raise ValueError("invalid K plane parameters")
    return ids, pivot, q, t


def apply(cache, code):
    count = len(cache) * 8
    ids, pivot, q, t = _unpack(code, count)
    dense = torch.zeros(count, 130, dtype=torch.float64)
    dense[ids] = torch.cat((pivot[:, None].double(), q, t[:, None]), 1)
    changes = []
    for (k, _), layer in zip(cache, dense.cuda().view(-1, 8, 130), strict=True):
        old = k[0, :, 1:-64]
        new = _rotate(old, layer[:, 0].long(), layer[:, 1:129], layer[:, -1])
        changes.append(torch.stack(((new != old).any((1, 2)), torch.isfinite(new).all((1, 2)))))
        old.copy_(new)
    changed, finite = torch.cat(changes, 1).cpu()
    if not finite.all() or not changed.equal(dense[:, -1] != 0):
        raise ValueError("nonfinite or ineffective K plane")
    return cache


def repair(kv, decoded, packet, limit, stats):
    proposals = []
    for (truth, _), (key, _) in zip(kv, decoded, strict=True):
        x, y = key[0], truth[0].double()
        old = x[:, 1:-64]
        pivot, q, t = _fit(old.double(), y[:, 1:-64])
        error = x.double() - y
        before = _metrics(error)
        error[:, 1:-64] = _rotate(old, pivot, q, t).double() - y[:, 1:-64]
        proposals.append(torch.cat((pivot[:, None], q, t[:, None], before, _metrics(error)), 1))
    rows = torch.cat(proposals).cpu()
    if not torch.isfinite(rows).all():
        raise ValueError("nonfinite K plane fit")
    before, after = rows[:, 130:133], rows[:, 133:]
    ids = _admit(before, after).nonzero().flatten()
    ids = ids[(before[ids, 1] - after[ids, 1]).argsort(descending=True, stable=True)]
    stats["plane_eligible"] = len(ids)
    ids = ids[:max(0, (limit - stats["inner_bytes"]) // 69)]
    code = _pack(ids, rows[ids, 0], rows[ids, 1:129], rows[ids, 129])
    while len(code) and response._size((*packet, code)) > limit:
        code = code[:-1].clone()
    if len(code):
        packet = (*packet, code)
    ids = ids[:len(code)]
    actual = before.clone()
    actual[ids] = after[ids]
    buf = io.BytesIO()
    torch.save(packet, buf)
    assert buf.tell() <= limit
    stats.update(plane_heads=len(code), plane_before=before.sum(0).tolist(), plane_after=actual.sum(0).tolist(),
                 plane_sha256=hashlib.sha256(buf.getbuffer()).hexdigest())
    return packet


def verify(kv, before, after, stats):
    checks = []
    for (truth, _), (x, v), (y, w) in zip(kv, before, after, strict=True):
        assert torch.equal(v, w) and torch.equal(x[:, :, :1], y[:, :, :1])
        assert torch.equal(x[:, :, -64:], y[:, :, -64:])
        a, b = (_metrics(z[0].double() - truth[0].double()) for z in (x, y))
        changed = (x[0] != y[0]).any((1, 2))
        assert changed.equal(_admit(a, b))
        checks.append(changed)
    assert int(torch.stack(checks).sum()) == stats["plane_heads"]


def check():
    x = torch.eye(128, device="cuda", dtype=torch.float64)[None, :2].repeat(2, 1, 1)
    y = x.clone()
    y[:, :, :2] = x.new_tensor([[[.6, -.8], [.8, .6]], [[.6, .8], [-.8, .6]]])
    pivot, q, t = _fit(x, y)
    assert pivot.tolist() == [0, 0] and q[:, 1].tolist() == [7., -7.] and t.tolist() == [.5, .5]
    assert _rotate(x.bfloat16(), pivot, q, t).equal(y.bfloat16())
    assert not _fit(x, x)[2].any() and not _fit(x, x + 1e-10 * y)[2].any()
    direction = q.clone()
    direction[:, 2] = 3
    u = _unit(direction)
    p = x[:, 0]
    plane = torch.stack((p, u), -1)
    target = x + (x @ plane) @ (y[:1, :, :2] - x[:1, :, :2]) @ plane.mT
    assert _rotate(x.bfloat16(), pivot, direction, t).equal(target.bfloat16())
    gain = (x - y).square().sum((1, 2))
    torch.testing.assert_close(gain, 4 * t * (1.6 - 1.2 * t) / (1 + t.square()))
    error = x.new_zeros(1, 68, 128)
    error[0, 1:3] = x[0]
    error[0, -1, 1] = -2
    metrics = _metrics(error)
    torch.testing.assert_close(_metrics(error + 3)[:, 1:], metrics[:, 1:])
    assert metrics[0, 2] >= torch.cdist(error, error).max()

    base = torch.zeros(1, 8, 67, 128, device="cuda", dtype=torch.bfloat16)
    base[0, 0, 1:3] = x[0]
    truth = base.clone()
    truth[0, 0, 1:3] = y[0]
    truth[0, 0, -1, 3] = .125
    kv, cache = [(truth, base)], [(base, base)]
    packet = (torch.ones(5), None)
    stats = dict(inner_bytes=response._size(packet))
    limit = response._size((*packet, torch.zeros(1, 69, dtype=torch.uint8)))
    assert repair(kv, cache, packet, limit - 1, stats) is packet
    assert repair(cache, cache, packet, limit, stats) is packet
    result = repair(kv, cache, packet, limit, stats)
    assert response._size(result) == limit and stats["plane_heads"] == 1
    code = result[2]
    restored = apply([(base.clone(), base)], code)
    verify(kv, cache, restored, stats)
    assert restored[0][0][0, 0, 1:3].equal(y[0].bfloat16())
    for col, byte in ((0, 8), (2, 128), (3, 255), (3, 120), (68, 124), (68, 0)):
        bad = code.clone()
        if col == 68:
            bad[0, 67] = 0
        bad[0, col] = byte
        try:
            _unpack(bad, 8)
        except ValueError:
            continue
        raise AssertionError("accepted malformed plane")
    for bad in (code.float(), code[:0], code[:, :-1], code.repeat(2, 1), code * 0):
        try:
            _unpack(bad, 8)
        except ValueError:
            continue
        raise AssertionError("accepted malformed plane payload")
    ones = torch.ones_like(x).bfloat16()
    assert _rotate(ones, pivot, q, t * 1e-6).equal(ones)
