"""Translate the middle keys of a head to preserve readout under shared appends."""

import hashlib
import io

import torch

from notes.lag_pq import channel, mass, value_key


FIT = 48 * 4
METRICS = ("lower", "upper", "static", "updated", "gap", "residual", "flips")


def _bounds(log_ratio, original, decoded, radius):
    # Normalize by the larger history mass. The competitor has mass t in these units.
    swap = (log_ratio < 0)[..., None]
    x = torch.where(swap, decoded, original)
    y = torch.where(swap, original, decoded)
    r = (-log_ratio.abs()).exp()
    k = -(-log_ratio.abs()).expm1()
    delta = x - y
    a = delta.norm(dim=-1)
    slope = delta + k[..., None] * y
    c = slope.norm(dim=-1) + k * radius
    # Maximize the triangle envelope, then evaluate the exact error at its peak.
    excess = (c - (1 + r) * a).clamp_min(0)
    root = (r * (c - a) * (c - r * a)).clamp_min(0).sqrt()
    t = r * excess / (root + r * a).masked_fill(excess == 0, 1)
    denom = (1 + t) * (r + t)
    exact = ((r[..., None] * delta + t[..., None] * slope).norm(dim=-1) + k * t * radius) / denom
    upper = (r * a + t * c) / denom
    return exact, upper, a


def _read(q, k, v, future):
    logits = q @ k.float().mT
    logits[:, :, -64:].masked_fill_(future, -torch.inf)
    top = logits[:, :, 1:-64].argmax(-1)
    peak = logits.amax(-1, keepdim=True)
    weights = logits.sub_(peak).exp_()
    total = weights.sum(-1)
    share = weights[:, :, 1:-64].sum(-1) / total
    output = (weights @ v.float()) / total[..., None]
    return (peak.squeeze(-1).double() + total.double().log(), output.double(), share, top)


def _fit(q, share, gap):
    x = q.double() * share[..., None]
    gram = x.mT @ x
    diag = gram.diagonal(dim1=-2, dim2=-1)
    diag.add_(diag.mean(1, keepdim=True).clamp_min(1e-12))
    b, info = torch.linalg.solve_ex(gram, x.mT @ gap.unsqueeze(-1))
    b = b.squeeze(-1).masked_fill(info[:, None] != 0, 0)
    scale = (b.abs().amax(1, keepdim=True) / 7).clamp_min(1e-7)
    code = channel.pack(b / scale * channel.STEP).cuda()
    units = mass._direction(code, torch.ones_like(scale))
    limit = units.double().norm(dim=1) * q.double().norm(dim=2).amax(1)
    scale = torch.minimum(scale, .999 / limit[:, None].clamp_min(1e-12)).half()
    shift = mass._direction(code, scale)
    return code, scale, shift, limit * scale[:, 0].double()


def _batch(kv, current, queries):
    q = torch.cat([x[0, :, -64:].reshape(8, 4, 64, 128) for x in queries])
    q = q.transpose(1, 2).flatten(1, 2).float() * (128 ** -.5)
    positions = torch.arange(64, device=q.device)
    future = positions > positions.repeat_interleave(4)[:, None]

    def collect(pairs):
        return (torch.cat([x[i][0] for x in pairs]) for i in range(2))

    k, v = collect(kv)
    keys, values = collect(current)
    log, out, _, _ = _read(q, k, v, future)
    radius = v[:, -64:-16].double().norm(dim=-1).amax(1, keepdim=True)
    old, base, share, top = _read(q, keys, values, future)
    code, scale, shift, cap = _fit(q[:, :FIT], share[:, :FIT], (log - old)[:, :FIT])
    keys[:, 1:-64].add_(shift[:, None])
    new, trial, _, updated = _read(q, keys, values, future)
    lower, _, static = _bounds(log - old, out, base, radius)
    _, upper, after = _bounds(log - new, out, trial, radius)
    metrics = torch.stack((lower, upper, static, after, (log - old).abs(), (log - new).abs(),
                           (top != updated).double()), 2)
    return code, scale, cap, metrics[:, :FIT].mean(1), metrics[:, FIT:].mean(1)


def repair(kv, current, queries, packet, limit, stats):
    batches = [_batch(kv[i:i+6], current[i:i+6], queries[i:i+6]) for i in range(0, len(kv), 6)]
    code, scale, cap, fit, held = (torch.cat(parts).cpu() for parts in zip(*batches, strict=True))
    if not all(torch.isfinite(x).all() for x in (scale, cap, fit, held)):
        raise ValueError("nonfinite continuation statistics")
    gain = fit[:, 0] - fit[:, 1]
    valid = (fit[:, 3] <= fit[:, 2]) & (cap > 0) & (cap <= 1)
    gain.masked_fill_(~valid | (gain <= 1e-12), 0)
    result = value_key._allocate(packet, code, scale, gain, limit)
    ids = result[2][0].long() if result is not packet else torch.empty(0, dtype=torch.long)
    digest = stats["inner_sha256"]
    if len(ids):
        wire = io.BytesIO()
        torch.save(result, wire)
        digest = hashlib.sha256(wire.getbuffer()).hexdigest()
    stats.update(shift_eligible=int((gain > 0).sum()), shift_heads=len(ids), shift_sha256=digest,
                 shift_cap=float(cap[ids].max()) if len(ids) else 0.)
    for name, values in (("fit", fit), ("held", held)):
        for field, total in zip(METRICS, values[ids].sum(0).tolist(), strict=True):
            stats[f"shift_{name}_{field}"] = total
    return result


def apply(cache, patch):
    count = 8 * len(cache)
    if (not isinstance(patch, tuple) or len(patch) != 3 or cache[0][0].size(2) < 193
            or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu"
                   or not t.is_contiguous() for t in patch)):
        raise ValueError("invalid continuation patch")
    ids, code, scale = patch
    if (ids.dtype != torch.int16 or ids.ndim != 1 or not 0 < len(ids) <= count
            or (ids < 0).any() or (ids >= count).any() or len(ids.unique()) != len(ids)
            or code.dtype != torch.uint8 or code.shape != (len(ids), 64)
            or ((code & 15) == 15).any() or (code >> 4 == 15).any() or (code == 0x77).all(1).any()
            or scale.dtype != torch.float16 or scale.shape != (len(ids), 1)
            or not (scale > 0).all() or not torch.isfinite(scale).all()):
        raise ValueError("invalid continuation factors")
    shifts = torch.zeros(count, 128)
    shifts[ids.long()] = mass._direction(code, scale)
    checks = []
    for (k, _), shift in zip(cache, shifts.cuda().split(8), strict=True):
        middle = k[0, :, 1:-64]
        changed = (middle.float() + shift[:, None]).bfloat16()
        checks.append(((changed != middle).any((1, 2)) == (shift != 0).any(1)) & changed.isfinite().all((1, 2)))
        middle.copy_(changed)
    if not torch.stack(checks).all():
        raise ValueError("ineffective or nonfinite continuation shift")
    return cache


def verify(kv, before, after, stats):
    active = []
    for (k, v), (key, value) in zip(before, after, strict=True):
        assert torch.equal(v, value) and torch.equal(k[:, :, 0], key[:, :, 0])
        assert torch.equal(k[:, :, -64:], key[:, :, -64:])
        active.append((k != key).any((2, 3)))
    assert int(torch.cat(active).sum()) == stats["shift_heads"]


def check():
    d = torch.tensor([0., 1., -2., 3.], device="cuda", dtype=torch.float64)
    x = d.new_tensor([[1., 0.], [2., 0.], [1., 0.], [-1., 2.]])
    y = d.new_tensor([[0., 1.], [2., 0.], [2., 0.], [3., -1.]])
    lo, hi, a = _bounds(d, x, y, 2.)
    torch.testing.assert_close(lo[0], a[0])
    torch.testing.assert_close(lo[1], 4 * (d[1] / 4).tanh())
    torch.testing.assert_close(lo, _bounds(-d, y, x, 2.)[0])
    assert (lo <= hi + 1e-12).all() and (lo >= a - 1e-12).all()
    t = torch.linspace(0, 10, 501, device=d.device, dtype=d.dtype)[:, None]
    p, r = 1 / (1 + t / d.exp()), 1 / (1 + t)
    grid = (p[..., None] * x - r[..., None] * y).norm(dim=-1) + 2 * (p - r).abs()
    assert (grid <= hi + 1e-12).all()

    k = torch.zeros(1, 8, 193, 128, dtype=torch.bfloat16, device="cuda")
    truth, v = k.clone(), k.clone()
    truth[0, 0, 1:-64, 0] = .5
    truth[0, 0, 1:-64, 1] = -.5
    v[:, :, -64:, 0] = 1
    q = k.new_zeros((1, 32, 64, 128))
    q[..., 0] = 128 ** .5
    src, base = [(truth, v)], [(k, v)]
    packet = (None, None)
    stats = dict(inner_sha256="0"*64)
    assert repair(base, base, [q], packet, 8192, stats) is packet
    assert repair(src, base, [q], packet, 1, stats) is packet
    full = repair(src, base, [q], packet, 8192, stats)
    ids, code, scale = full[2]
    assert ids.tolist() == [0] and 0 < stats["shift_cap"] <= 1
    assert stats["shift_fit_lower"] > stats["shift_fit_upper"]
    assert stats["shift_fit_static"] > stats["shift_fit_updated"]
    actual = apply([(k.clone(), v)], full[2])
    verify(src, base, actual, stats)
    assert (actual[0][0][0, 0, 1:-64, 0] > 0).all()
    q[:, :, -16:, 1] = q[:, :, -16:, 0]
    v[:, :, -16:, 0] = 4
    other = repair(src, base, [q], packet, 8192, stats)
    assert all(torch.equal(a, b) for a, b in zip(full[2], other[2], strict=True))
    assert stats["shift_held_residual"] > .1 and stats["shift_held_gap"] < 1e-6
    for bad in (None, (ids + 8, code, scale), (ids, code[:, :63], scale),
                (ids.repeat(2), code.repeat(2, 1), scale.repeat(2, 1)),
                (ids, code.new_full(code.shape, 255), scale), (ids, code.new_full(code.shape, 119), scale),
                (ids, code.new_zeros(code.shape), scale * 0),
                (ids, code.new_zeros(code.shape), scale * float("nan"))):
        try:
            apply([(k.clone(), v)], bad)
        except ValueError:
            continue
        raise AssertionError("accepted invalid continuation patch")
