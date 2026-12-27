"""Predict radial key error from the energy of the decoded BF16 rows."""

import io

import torch

from notes.lag_pq import response


def _feature(y):
    w = y.square().sum(-1)
    positive = w > 0
    count = positive.sum(1, keepdim=True)
    ordered = w.masked_fill(~positive, torch.inf).sort(dim=1).values
    median = ordered.gather(1, ((count - 1) // 2).clamp_min(0))
    median.masked_fill_(count == 0, 1)
    u = (w - median) / (w + median)
    total = w.sum(1, keepdim=True)
    mean = (w * u).sum(1, keepdim=True) / total.masked_fill(total == 0, 1)
    return w, (u - mean) / 2


def _write(y, z, slope):
    return (y * (1 + slope.double()[:, None] * z).unsqueeze(-1)).bfloat16()


def extend(original, cache, packet, limit, stats):
    slopes = torch.zeros(len(cache), 8, dtype=torch.float16)
    result = (*packet, slopes)
    stats.update(energy_heads=0, energy_rows=0, energy_gain=0., energy_bytes=0)
    if len(packet) != 3 or response._size(result) > limit:
        return packet
    fits = []
    for (truth, _), (key, _) in zip(original, cache, strict=True):
        y = key[0, :, 1:-64].double()
        residual = truth[0, :, 1:-64].double() - y
        w, z = _feature(y)
        a = ((residual * y).sum(-1) * z).sum(1)
        c = (w * z.square()).sum(1)
        slope = (a / c.masked_fill(c == 0, 1)).clamp(-.25, .25).half()
        delta = _write(y, z, slope).double() - y
        gain = (delta * (2 * residual - delta)).sum((1, 2))
        rows = delta.ne(0).any(-1).sum(1)
        fits.append(torch.stack((slope.double(), gain, rows.double())))
    values, gains, rows = torch.stack(fits, 1).cpu()
    if not torch.isfinite(gains).all():
        raise ValueError("nonfinite key energy gain")
    keep = gains > 0
    if not keep.any():
        return packet
    slopes[keep] = values[keep].half()
    size = response._size(result)
    if size > limit:
        return packet
    stats.update(energy_heads=int(keep.sum()), energy_rows=int(rows[keep].sum()),
                 energy_gain=float(gains[keep].sum()), energy_bytes=size - stats["first_wire"])
    return result


def apply(cache, slopes):
    if (not isinstance(slopes, torch.Tensor) or slopes.device.type != "cpu"
            or slopes.dtype != torch.float16 or slopes.shape != (len(cache), 8)
            or not slopes.is_contiguous() or not (slopes.abs() <= .25).all() or not slopes.any()):
        raise ValueError("invalid key energy slopes")
    for (key, _), slope in zip(cache, slopes.cuda(), strict=True):
        dst = key[0, :, 1:-64]
        y = dst.double()
        dst.copy_(_write(y, _feature(y)[1], slope))
    if not torch.stack([torch.isfinite(key).all() for key, _ in cache]).all():
        raise ValueError("nonfinite corrected keys")
    return cache


def check():
    k = torch.zeros(1, 8, 193, 128, device="cuda", dtype=torch.bfloat16)
    k[0, 0, 1:65, 0], k[0, 0, 65:129, 0] = 1, 2
    k[0, 1, :, 0], k[0, 2, 1, 0], k[0, 3, 1:32, 0] = 1, 1, 1
    v = torch.ones_like(k)
    x = k.clone()
    x[0, 0, 1:65, 0], x[0, 0, 65:129, 0] = .96875, 2.015625
    x[0, 1:4] *= 2
    packet = (None, None, None)
    stats = {"first_wire": response._size(packet)}
    current = [(k, v)]
    original = [(x, v)]
    assert extend(current, current, packet, 8192, stats) is packet
    assert extend(original, current, packet, 1, stats) is packet
    assert extend(original, current, packet[:2], 8192, stats) == packet[:2]
    candidate = extend(original, current, packet, 8192, stats)
    assert stats["energy_heads"] == 1 and stats["energy_rows"] == 128 and stats["energy_gain"] > 0
    buf = io.BytesIO()
    torch.save(candidate, buf)
    assert buf.tell() == stats["first_wire"] + stats["energy_bytes"]
    buf.seek(0)
    slopes = torch.load(buf, weights_only=True)[3]
    assert slopes.count_nonzero() == 1 and abs(slopes[0, 0].item() - 25 / 192) < .0001
    (out, value), = apply([(k.clone(), v.clone())], slopes)
    assert torch.equal(out[:, 0], x[:, 0]) and torch.equal(out[:, 1:], k[:, 1:]) and torch.equal(value, v)
    for bad in (None, slopes.float(), slopes[:, :7], slopes * 0, slopes * 3, slopes * torch.nan):
        try:
            apply(current, bad)
        except ValueError:
            continue
        raise AssertionError("invalid slope accepted")
