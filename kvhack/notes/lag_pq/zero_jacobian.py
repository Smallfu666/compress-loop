"""Repair V with a decoded K coordinate fitted to the zero-query attention derivative."""

import hashlib
import io

import torch


def _center(x):
    return x - x.mean(1, keepdim=True)


def _fit(x, d, e):
    a = _center(x[:, 1:-64])
    g = a.mT @ a
    dd = d.square().sum((1, 2))
    ee = e.square().sum((1, 2))
    weight = dd / ee.masked_fill(ee == 0, 1)
    # The selected column of G is the change in the unnormalized derivative per unit V update.
    p = g.mT @ d + weight[:, None, None] * (a.mT @ e)
    h = p.abs().sum(-1)
    b = 128 * (g.square().sum(1) + weight[:, None] * g.diagonal(dim1=1, dim2=2))
    s = (h / b.masked_fill(b == 0, 1)).float()
    valid = (b > 0) & (dd > 0)[:, None] & (ee > 0)[:, None] & torch.isfinite(s)
    s = s.masked_fill(~valid, 0)
    gain = s.double() * (2 * h - s.double() * b)
    best, pivot = gain.max(1)
    heads = torch.arange(len(x), device=x.device)
    signs = torch.where(p[heads, pivot] >= 0, 1., -1.)
    return pivot, signs, s[heads, pivot].masked_fill(best <= 0, 0)


def _update(key, old, pivot, signs, scale):
    index = pivot[:, None, None].expand(-1, old.size(1), 1)
    feature = _center(key[:, 1:-64].gather(2, index).float())
    delta = feature * scale[:, None, None] * signs[:, None]
    return torch.where(delta == 0, old, (old.float() + delta).bfloat16())


def _metrics(d, error):
    rows = error[:, 1:-64].square().sum(-1)
    return torch.stack((d.square().sum((1, 2)), rows.sum(1),
                        error.mean(1).square().sum(1), rows.amax(1)), 1)


def _admit(before, after):
    return (after[:, :2] < before[:, :2]).all(1) & (after[:, 2:] <= before[:, 2:]).all(1)


def _pack(pivot, signs, scale):
    shifts = torch.arange(8, dtype=torch.uint8, device=signs.device)
    bits = ((signs > 0).byte().view(-1, 16, 8) << shifts).sum(2).byte()
    return torch.cat((pivot[:, None].byte(), bits, scale.contiguous().view(torch.uint8).view(-1, 4)), 1)


def _unpack(code, count):
    if (not isinstance(code, torch.Tensor) or code.device.type != "cpu" or code.dtype != torch.uint8
            or code.shape != (count, 21) or not code.is_contiguous()):
        raise ValueError("invalid Jacobian payload")
    pivot = code[:, 0].long()
    scale = code[:, 17:].flatten().clone().view(torch.float32)
    active = scale > 0
    if ((pivot >= 128).any() or not active.any() or not torch.isfinite(scale).all()
            or code[~active].any()):
        raise ValueError("invalid Jacobian parameters")
    bits = ((code[:, 1:17, None] >> torch.arange(8, dtype=torch.uint8)) & 1).flatten(1)
    return pivot, torch.where(bits.bool(), 1., -1.), scale


def apply(cache, code):
    pivot, signs, scale = _unpack(code, len(cache) * 8)
    changes = []
    for (k, v), j, direction, s in zip(cache, pivot.cuda().split(8), signs.cuda().split(8),
                                       scale.cuda().split(8), strict=True):
        old = v[0, :, 1:-64]
        new = _update(k[0], old, j, direction, s)
        changes.append(torch.stack(((new != old).any((1, 2)), torch.isfinite(new).all((1, 2)))))
        old.copy_(new)
    changed, finite = torch.cat(changes, 1).cpu()
    if not finite.all() or not changed.equal(scale > 0):
        raise ValueError("nonfinite or ineffective Jacobian correction")
    return cache


def repair(kv, decoded, packet, limit, stats):
    codes, measures = [], []
    for (k, v), (key, value) in zip(kv, decoded, strict=True):
        x, y, w = key[0].double(), v[0].double(), value[0].double()
        target = _center(k[0].double()).mT @ y
        xt = _center(x).mT
        d = target - xt @ w
        error = y - w
        pivot, signs, scale = _fit(x, d, error[:, 1:-64])
        before = _metrics(d, error)
        w[:, 1:-64] = _update(key[0], value[0, :, 1:-64], pivot, signs, scale)
        after = _metrics(target - xt @ w, y - w)
        codes.append(_pack(pivot, signs, scale))
        measures.append(torch.cat((before, after), 1))
    metrics = torch.cat(measures).cpu()
    if not torch.isfinite(metrics).all():
        raise ValueError("nonfinite Jacobian fit")
    before, after = metrics.chunk(2, 1)
    keep = _admit(before, after)
    code = torch.cat(codes).cpu()
    code[~keep] = 0
    eligible = int(keep.sum())
    buf = io.BytesIO()
    if eligible:
        torch.save((*packet, code), buf)
    if eligible and buf.tell() <= limit:
        packet = (*packet, code)
        digest = hashlib.sha256(buf.getbuffer()).hexdigest()
    else:
        keep.zero_()
        digest = stats["inner_sha256"]
    stats.update(jac_heads=int(keep.sum()), jac_eligible=eligible, jac_sha256=digest,
                 jac_before=before.sum(0).tolist(), jac_after=torch.where(keep[:, None], after, before).sum(0).tolist())
    return packet


def verify(kv, before, after, stats):
    checks = []
    for (k, v), (x, w), (key, updated) in zip(kv, before, after, strict=True):
        assert torch.equal(x, key) and torch.equal(w[:, :, :1], updated[:, :, :1])
        assert torch.equal(w[:, :, -64:], updated[:, :, -64:])
        target = _center(k[0].double()).mT @ v[0].double()
        xt = _center(x[0].double()).mT
        a, b = (_metrics(target - xt @ z[0].double(), v[0].double() - z[0].double()) for z in (w, updated))
        changed = (w[0] != updated[0]).any((1, 2))
        assert changed.equal(_admit(a, b))
        checks.append(changed)
    assert int(torch.stack(checks).sum()) == stats["jac_heads"]


def check():
    from notes.lag_pq import response

    keys = torch.tensor([[[-1.], [0.], [1.]]], device="cuda", dtype=torch.float64)
    values = keys.square() * 3 - 2
    assert not values.sum() and not (_center(keys).mT @ values).any()
    assert (keys.mT * 10).softmax(-1) @ values > .99
    y = torch.cat((keys, values), 2)
    eps = 1e-5
    plus, minus = ((keys.mT * t).softmax(-1) @ y for t in (eps, -eps))
    torch.testing.assert_close((plus - minus) / (2 * eps), _center(keys).mT @ y / 3)
    # Perfecting the derivative with the opposite V slope would worsen reconstruction.
    target = _center(keys).mT @ keys
    mismatch = target - _center(-keys).mT @ (2 * keys)
    perfect = target - _center(-keys).mT @ (-keys)
    assert perfect.abs().max() == 0 < mismatch.abs().max()
    assert (keys + keys).square().sum() > (keys - 2 * keys).square().sum()

    k = torch.zeros(1, 8, 68, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.zeros_like(k)
    v = w.clone()
    k[0, 0, 1:4, 3:5] = keys[0]
    k[0, 1, -1, 7] = 1
    v[0, 1, -1, 7] = 1
    v[0, 1, 1, 7] = 1
    v[0, 0, 1:4] = keys[0] * (1 - 2 * (torch.arange(128, device="cuda") % 2))
    v[0, 0, -1, 0] = .25
    x = k[0].double()
    d = _center(x).mT @ v[0].double()
    e = v[0, :, 1:-64].double()
    j, signs, s = _fit(x, d, e)
    assert j[0] == 3 and s[0] == 1 and not s[1:].any()
    assert d[1, 7, 7] > 0 and e[1].any()
    assert (signs[0, ::2] == 1).all() and (signs[0, 1::2] == -1).all()
    assert not _fit(x, d, e * 0)[2].any() and not _fit(x, d * 0, e)[2].any()
    a = _center(x[:1, 1:-64])
    u = a[:, :, 3:4] * signs[:1, None]
    actual = d[:1].square().sum() + 4 * e[:1].square().sum()
    actual -= (d[:1] - a.mT @ u).square().sum() + 4 * (e[:1] - u).square().sum()
    assert actual == 128 * (8 + 4 * 2)
    assert _update(k[0], torch.ones_like(v[0, :, 1:-64]), j, signs, s * 1e-6).eq(1).all()

    kv, cache = [(k, v)], [(k, w)]
    packet = (torch.ones(5), None)
    stats = dict(inner_sha256="unused")
    limit = response._size((*packet, torch.zeros(8, 21, dtype=torch.uint8)))
    assert repair(kv, cache, packet, limit - 1, stats) is packet
    assert repair(cache, cache, packet, limit, stats) is packet
    result = repair(kv, cache, packet, limit, stats)
    assert response._size(result) == limit and stats["jac_heads"] == 1
    code = result[2]
    restored = apply([(k, w.clone())], code)
    verify(kv, cache, restored, stats)
    assert restored[0][1][0, 0, 1:4].equal(v[0, 0, 1:4])
    for row, col, byte in ((0, 0, 128), (1, 1, 1), (0, 20, 255), (0, 20, 127)):
        bad = code.clone()
        bad[row, col] = byte
        try:
            apply([(k, w.clone())], bad)
        except ValueError:
            continue
        raise AssertionError("accepted malformed Jacobian record")
    for bad in (code.float(), code[:0], code[:, :-1], code.repeat(2, 1), code * 0, code):
        try:
            apply([(w, w.clone())], bad)
        except ValueError:
            continue
        raise AssertionError("accepted invalid or ineffective Jacobian payload")
