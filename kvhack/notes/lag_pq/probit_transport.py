"""Transport decoded value contrast under a two-key Gaussian query prior."""

import hashlib
import io
import math

import torch


def _pairs(packet):
    # Pair before filtering so that an excluded tail row never changes a partner.
    order, sizes = packet[0][0][3][1:3]
    rows = order.tolist()
    pairs, start = [], 0
    for size in sizes.tolist():
        end = start + size
        pairs.extend((i+1, j+1) for i, j in zip(rows[start:end:2], rows[start+1:end:2])
                     if max(i, j) < len(rows) - 64)
        start = end
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)


def _moments(x, w, query):
    # Average over the four GQA streams, query positions and RoPE partners.
    var = query.float().square().reshape(8, 4, 64, 2, 64).mean((1, 2, 3))
    weight = var.repeat(1, 2)[:, None, :] / 128
    a = (x.square() * weight).sum(-1)
    b = (w.square() * weight).sum(-1)
    c = (x * w * weight).sum(-1)
    noise = 1.7 ** 2
    auto = (b / (b + noise)).clamp(0, 1).asin()
    cross = (c / ((a + noise) * (b + noise)).sqrt()).clamp(-1, 1).asin()
    return auto * (2 / math.pi), cross * (2 / math.pi)


def _move(left, right, t):
    step = (left.float() - right.float()) * .5 * t.float()[..., None]
    x = (left.float() + step).bfloat16()
    y = (right.float() - step).bfloat16()
    a, b = left.double(), right.double()
    dx, dy = x.double() - a, y.double() - b
    # An apparently cancelling subtraction can have rounded away a tiny endpoint.
    keep = ((dx == -dy) & (x.double() - dx == a) & (y.double() - dy == b)
            & (a + dx == x.double()) & (b + dy == y.double()) & torch.isfinite(dx))
    return torch.where(keep, x, left), torch.where(keep, y, right), (~keep).sum(-1)


def _layer(source, decoded, query, i, j):
    def difference(x):
        return x[0, :, i].float() - x[0, :, j].float()

    a, b = _moments(difference(source[0]), difference(decoded[0]), query)
    u = difference(source[1]) * .5
    left, right = decoded[1][0, :, i], decoded[1][0, :, j]
    v = (left.float() - right.float()) * .5
    denom = a * v.square().sum(-1)
    scale = b * (u * v).sum(-1) / denom.masked_fill(denom <= 0, 1) - 1
    t = scale.clamp(-.25, .25).half()
    x, y, dropped = _move(left, right, t)
    d = x.double() - left.double()
    e = source[1][0, :, i].double() - left.double()
    f = source[1][0, :, j].double() - right.double()
    first = (d * (2 * e - d)).sum(-1)
    second = (-d * (2 * f + d)).sum(-1)
    norm = d.square().sum(-1)
    v_only = a * ((e - f) * d).sum(-1) - a * norm
    gain = v_only + 2 * (b - a) * (u.double() * d).sum(-1)
    ok = ((denom > 0) & (b > 0) & torch.isfinite(scale) & torch.isfinite(gain)
          & (gain > 0) & (first >= 0) & (second >= 0) & (t != 0))
    return gain.masked_fill(~ok, 0), t, first + second, v_only, norm, dropped


def repair(kv, decoded, queries, packet, limit, stats):
    pairs = _pairs(packet)
    stats.update(transport_groups=len(pairs), transport_eligible=0, transport_pairs=0,
                 transport_positive=0, transport_dropped=0, transport_gain=0., transport_v_only=0.,
                 transport_sse_gain=0., transport_bound=0., transport_sha256=stats["inner_sha256"])
    room = limit - stats["inner_bytes"]
    if not len(pairs) or room < 6:
        return packet
    i, j = pairs.cuda().unbind(1)
    layers = (_layer(src, dst, q, i, j) for src, dst, q in zip(kv, decoded, queries, strict=True))
    gain, t, sse, v_only, norm, dropped = (torch.stack(x).flatten() for x in zip(*layers))
    stats["transport_eligible"] = int((gain > 0).sum())
    count = min(room // 6, stats["transport_eligible"])
    if not count:
        return packet
    rank = gain.argsort(descending=True, stable=True)[:count]
    ids, scales = rank.int().cpu(), t[rank].cpu()
    while count > 0:
        result = (*packet, (ids[:count].clone(), scales[:count].clone()))
        wire = io.BytesIO()
        torch.save(result, wire)
        if wire.tell() <= limit:
            take = rank[:count]
            stats.update(transport_pairs=count, transport_positive=int((scales[:count] > 0).sum()),
                         transport_dropped=int(dropped[take].sum()), transport_gain=float(gain[take].sum()),
                         transport_v_only=float(v_only[take].sum()), transport_sse_gain=float(sse[take].sum()),
                         transport_bound=float(norm[take].max().sqrt()),
                         transport_sha256=hashlib.sha256(wire.getbuffer()).hexdigest())
            return result
        count -= (wire.tell() - limit + 5) // 6
    return packet


def apply(cache, packet):
    pairs = _pairs(packet)
    m = len(pairs)
    code = packet[2]
    if (not isinstance(code, tuple) or len(code) != 2 or
            not all(isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.ndim == 1
                    and x.is_contiguous() for x in code)):
        raise ValueError("invalid transport payload")
    ids, scales = code
    if (ids.dtype != torch.int32 or scales.dtype != torch.float16 or not len(ids)
            or len(ids) != len(scales) or not ((ids >= 0) & (ids < len(cache)*8*m)).all()
            or not ((scales != 0) & (scales.abs() <= .25)).all()):
        raise ValueError("invalid transport index or scale")
    index, order = ids.long().sort()
    if (index[1:] == index[:-1]).any():
        raise ValueError("duplicate transport pair")
    counts = torch.bincount(index // (8*m), minlength=len(cache)).tolist()
    heads = (index // m % 8).cuda().split(counts)
    rows = pairs[index % m].cuda().split(counts)
    changed = []
    for (_, v), h, p, t in zip(cache, heads, rows, scales[order].cuda().split(counts), strict=True):
        if len(h):
            i, j = p.unbind(1)
            left, right = v[0, h, i], v[0, h, j]
            x, y, _ = _move(left, right, t)
            changed.append((x != left).any(-1).all() & (y != right).any(-1).all())
            v[0, h, i], v[0, h, j] = x, y
    if not torch.stack(changed).all():
        raise ValueError("ineffective transport")
    return cache


def factory(aligned, cap):
    class Transport(aligned):
        @torch.no_grad()
        def compress(self, kv, queries, info):
            packet = super().compress(kv, queries, info)
            n = kv[0][0].size(2)
            if n < 193:
                return packet
            return repair(kv, super().decompress(packet), queries, packet, cap*n, self.last_stats)

        def decompress(self, packet):
            if len(packet) == 3:
                return apply(super().decompress(packet[:2]), packet)
            return super().decompress(packet)

    return Transport


def verify(kv, before, restored, stats):
    gains, counts, bounds = [], [], []
    for (_, truth), (k, old), (key, new) in zip(kv, before, restored, strict=True):
        assert torch.equal(k, key) and torch.equal(old[:, :, 0], new[:, :, 0])
        assert torch.equal(old[:, :, -64:], new[:, :, -64:])
        d = new.double() - old.double()
        gain = (d * (2 * truth.double() - old.double() - new.double())).sum(-1)
        assert (gain >= 0).all()
        gains.append(gain.sum())
        counts.append((d != 0).any(-1).sum())
        bounds.append(d.square().sum(-1).max())
    assert int(torch.stack(counts).sum()) == 2 * stats["transport_pairs"]
    torch.testing.assert_close(float(torch.stack(gains).sum()), stats["transport_sse_gain"], atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(float(torch.stack(bounds).max().sqrt()), stats["transport_bound"])


def check():
    n = 71
    order = torch.tensor([0, 1, 6, 2, 3, 4, 5, *range(7, n-1)], dtype=torch.int16)
    packet = (((n, 1., None, (None, order, order.new_tensor([3, 2, 1, n-7]))), None), None)
    assert _pairs(packet).tolist() == [[1, 2], [3, 4]]
    q = torch.ones(1, 32, 64, 128, device="cuda")
    k = torch.zeros(1, 8, n, 128, dtype=torch.bfloat16, device="cuda")
    k[0, 1, 1], k[0, 2, 3] = 1, 1
    v = k.clone()
    v[0, 1, 2], v[0, 2, 4] = -1, -1
    src = v.clone()
    src[0, 1, 1:3] *= 1.25
    src[0, 2, 3:5] *= .75
    x = q.new_ones(8, 1, 128)
    a, b = _moments(x, x, q)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a, torch.full_like(a, 2 / math.pi * math.asin(1 / (1 + 1.7**2))))
    x[..., :64] = -1
    assert not _moments(x, x.abs(), q)[1].any()
    left = q.new_tensor([1., 1., 1., 1.]).bfloat16()
    right = q.new_tensor([-1., .25, 2.**-80, 1.]).bfloat16()
    u, w, dropped = _move(left, right, q.new_tensor(.25).half())
    assert u[0] == 1.25 and w[0] == -1.25 and dropped >= 1
    assert u[2] == left[2] and w[2] == right[2]
    assert torch.equal(u.double() - left.double(), right.double() - w.double())
    stats = dict(inner_bytes=0, inner_sha256="0"*64)
    truth, base = [(k, src)], [(k, v)]
    assert repair(truth, base, [q], packet, 6, stats) is packet
    assert repair(truth, [(k*0, v)], [q], packet, 8192, stats) is packet
    assert repair(base, base, [q], packet, 8192, stats) is packet
    out = repair(truth, base, [q], packet, 8192, stats)
    ids, scales = out[2]
    assert sorted(ids.tolist()) == [2, 5] and sorted(scales.tolist()) == [-.25, .25]
    actual = apply([(k, v.clone())], out)
    assert torch.equal(actual[0][1], src)
    verify(truth, base, actual, stats)
    for bad in (None, (ids+16, scales), (ids, scales[:1]), (ids.repeat(2), scales.repeat(2)),
                (ids, scales*0), (ids, scales*2), (ids, scales*float("nan")), out[2]):
        try:
            apply([(k, v*0 if bad is out[2] else v.clone())], (*packet, bad))
        except ValueError:
            continue
        raise AssertionError("invalid transport code accepted")
