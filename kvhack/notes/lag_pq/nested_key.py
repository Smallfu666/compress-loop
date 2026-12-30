import hashlib
import io
import math

import torch

from notes.lag_pq import entropy, rates


def _bits(q, order):
    bands = entropy._band_rows(q.int(), order).reshape(-1, 1024, 8)
    bins = torch.where(bands.abs() > 127, 255, bands + 127)
    bins += 256 * torch.arange(1024, device=q.device)[None, :, None].int()
    counts = torch.bincount(bins.flatten().long(), minlength=1024 * 256).view(1024, 256).double()
    bits = (counts * ((len(bands) * 8) / counts.clamp_min(1)).log2()).sum(1)
    return (bits + 16 * counts[:, 255]).view(4, 256).sum(0)


def _select(gain, cost, limit, order):
    valid = gain > 0
    take = valid[order] & ((cost * valid)[order].cumsum(0) <= limit)
    return order[take]


def _projected(error, change, basis):
    h = basis @ basis.T
    return ((change @ h) * (2 * error - change)).sum(dtype=torch.float64)


def _trial(q, packet, paid):
    trial = entropy.pack_swaps(q, packet)
    size = entropy.size(trial)
    if size > paid:
        return packet, size
    received = entropy.decode(trial, 1., len(q))
    assert torch.equal(received, q)
    return trial, size


def _options(x, target, weights, step, restored):
    q = (target / step).round()
    fine = (2 * target / step).round()
    assert torch.equal(q * step, restored)
    safe = (fine.abs() <= 32767) & ((fine - 2 * q).abs() <= 1) & (weights <= 2)
    safe = safe.reshape(len(x), 256, 8).all((0, 2))
    old = restored / weights
    new = fine * step / (2 * weights)
    # Use the rounded decoder values, including the final FP32 division.
    before = ((x - old) * weights).square()
    after = ((x - new) * weights).square()
    gain = (before - after).reshape(len(x), 256, 8).sum((0, 2), dtype=torch.float64)
    if not torch.isfinite(gain).all():
        raise ValueError("nonfinite nested K distortion")
    return q, fine, old, new, gain.masked_fill(~safe, 0), before, after


def refine(x, target, weights, blocks, queries, packet, step, restored, paid, stats):
    if not 0 < step < math.inf or not ((weights >= .25) & (weights <= 4)).all():
        raise ValueError("invalid nested K grid")
    buf = io.BytesIO()
    torch.save((weights.cpu(), packet, step), buf)
    base = entropy.size(packet)
    stats.update(nest_original=hashlib.sha256(buf.getbuffer()).hexdigest(), nest_base=base,
                 nest_limit=paid, nest_trial=base, nest_groups=0, nest_used=0, nest_zero=0,
                 nest_nonzero=0, nest_worse=0, nest_gain=0., nest_before=0., nest_joint=0.,
                 nest_bits=0., index_gain=0., index_bits=0., index_groups=0)
    baseline = packet, weights, restored
    if "bands" not in packet or paid <= base:
        return baseline
    q, fine, old, new, gain, before, after = _options(x, target, weights, step, restored)
    order = entropy._order(packet["bands"], len(q))
    cost = (_bits(fine, order) - _bits(q, order)).clamp_min(1)
    limit = 8 * (paid - base) * .8
    groups = _select(gain, cost, limit, (gain / cost).argsort(descending=True, stable=True))
    index = _select(gain, cost, limit, torch.arange(len(cost), device=x.device))
    stats.update(nest_before=float(before.sum(dtype=torch.float64)), nest_groups=len(groups),
                 nest_bits=float(cost[groups].sum()), index_gain=float(gain[index].sum()),
                 index_bits=float(cost[index].sum()), index_groups=len(index))
    if not len(groups):
        return baseline
    mask = torch.zeros_like(gain, dtype=torch.bool)
    mask[groups] = True
    mask = mask.repeat_interleave(8)
    change = torch.where(mask, new - old, 0.)
    joint = x.new_zeros((), dtype=torch.float64)
    for i, (_, scale, basis, *_) in enumerate(blocks):
        cols = slice(i * 1024, (i + 1) * 1024)
        b = basis * rates._energy(queries, i, scale).sqrt()
        joint += _projected((x[:, cols] - old[:, cols]).double(), change[:, cols].double(), b.double())
    stats.update(nest_joint=float(joint), nest_gain=float(gain[groups].sum()))
    if not math.isfinite(stats["nest_joint"]):
        raise ValueError("nonfinite projected K gain")
    if joint <= 0:
        return baseline
    symbols = torch.where(mask, fine, q)
    selected, size = _trial(symbols, packet, paid)
    stats["nest_trial"] = size
    if selected is packet:
        return baseline
    divisor = torch.where(mask, 2 * weights, weights)
    values = symbols * step
    decoded = values / divisor
    assert torch.equal(decoded, torch.where(mask, new, old))
    changed = decoded != old
    assert torch.equal(changed, mask & (symbols != 2 * q))
    assert torch.equal(changed.reshape(len(q), 256, 8).any((0, 2)), mask[::8])
    stats.update(nest_used=len(groups), nest_zero=int((changed & (q == 0)).sum()),
                 nest_nonzero=int((changed & (q != 0)).sum()), nest_worse=int((changed & (after > before)).sum()))
    return selected, divisor, values


def verify(old, new, rows, stats):
    w, a, step = old[1:]
    v, b, delta = new[1:]
    assert delta == step and a.keys() == b.keys()
    if "bands" in a:
        assert torch.equal(a["bands"], b["bands"])
    mask = (v != w).view(256, 8)
    assert torch.equal(mask.all(1), mask.any(1)) and int(mask.all(1).sum()) == stats["nest_used"]
    assert torch.equal(v, torch.where(mask.flatten(), 2 * w, w))
    q, r = (entropy.decode(p, 1., rows) for p in (a, b))
    columns = mask.flatten().cuda()
    assert torch.where(columns, (r - 2 * q).abs() <= 1, r == q).all()
    changed = (r * delta / v.cuda()) != (q * step / w.cuda())
    assert int((changed & (q == 0)).sum()) == stats["nest_zero"]
    assert int((changed & (q != 0)).sum()) == stats["nest_nonzero"]


def check():
    x = torch.zeros(17, 2048, device="cuda")
    x[0, 1024:1032] = x.new_tensor([.4, -.4, 1.4, -1.4, 1., .25, .75, -.75])
    x[1, 8:11] = x.new_tensor([.25 - 2**-26, .25, .25 + 2**-25])
    x[0, 0] = 16384
    x[0, 1] = .4
    w = x.new_ones(2048, dtype=torch.float16)
    q, fine, old, new, gain, *_ = _options(x, x, w, 1., x.round())
    assert fine[1, 8:11].tolist() == [0, 0, 1]
    assert gain[0] == 0 and gain[128] > 0
    assert fine[0, 1024:1032].tolist() == [1, -1, 3, -3, 2, 0, 2, -2]
    assert old[0, 1028] == new[0, 1028]
    assert not len(_select(gain, torch.ones_like(gain), 0, gain.argsort()))
    e = x.new_tensor([[.3, .3, -.2]])
    t = x.new_tensor([[.5, .5, 0.]])
    b = x.new_ones(3, 1)
    assert _projected(e, t, b) < 0
    for part in (.5, 0.), (0., .5):
        assert _projected(e, e.new_tensor([[*part, 0.]]), b) > 0
    packet = entropy.pack_swaps(q, {"bands": entropy._bands(x)[1]})
    assert _trial(q, packet, 0)[0] is packet
    assert _trial(q, packet, entropy.size(packet))[0] is not packet
    for p, paid in ((packet, entropy.size(packet)), (entropy.pack_swaps(q, {}), 10**6)):
        data = refine(x, x, w, [], [], p, 1., q, paid, {})
        assert all(a is b for a, b in zip(data, (p, w, q), strict=True))
