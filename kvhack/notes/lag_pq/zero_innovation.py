"""Back-project the transmitted V innovation onto zero K symbols."""

import copy
import io
from types import SimpleNamespace

import torch

from notes.lag_pq import omitted_side, pairing, response
from solutions.latent_residual import _rotate, _tree


def read(codec, decode, packet):
    reader = copy.copy(codec)
    reader.received = []
    cache = decode(reader, packet)
    received, = reader.received
    return cache, received


def _features(k, r, cross, step):
    r64 = r.double()
    moment = r64.T @ r64 / len(r)
    moment.diagonal().add_(step ** 2 / 12)
    proj = torch.linalg.solve(moment, cross.T.double())
    f = r @ proj.float()
    f.masked_fill_(k != 0, 0)
    rms = f.square().mean(0).sqrt()
    return f / rms.masked_fill(rms == 0, 1)


def _fit(x, basis, error):
    gram = (x.T @ x) * (basis @ basis.T)
    ridge = .01 * gram.diagonal().mean()
    if ridge == 0:
        return x.new_zeros(x.size(1), dtype=torch.float16)
    gram.diagonal().add_(ridge)
    rhs = (x * (error @ basis.T)).sum(0)
    slope, info = torch.linalg.solve_ex(gram.double(), rhs.double())
    slope = slope.half()
    if info != 0 or not torch.isfinite(slope).all():
        return torch.zeros_like(slope)
    return slope


def _blocks(codec, received, base):
    z, plan = received
    step, weights, _, delta = base[3][4]
    for i, (part, block, cross) in enumerate(zip(z.split(1536, 1), codec.blocks, codec.cross, strict=True)):
        if cross is None:
            continue
        f = _features(part[:, :1024], part[:, 1024:], cross, step)
        x = f.clone()
        _rotate(x, reversed(plan))
        half_step = delta / (2 * weights[i*1024:(i+1)*1024].cuda().float())
        yield i, x[:-64], block[2] * block[1], f, half_step


def _keys(cache, i):
    return torch.cat([k[0, :, 1:-64].transpose(0, 1) for k, _ in cache[18*i:18*i+18]], 1).float()


def _write(frozen, rot, old, x, basis, slope):
    change = (x * slope.float()) @ basis
    return (old + frozen.rope(change.view_as(old), *rot)).bfloat16()


def _gain(error, delta):
    return (delta * (2 * error - delta)).sum(dtype=torch.float64)


def extend(codec, received, original, cache, packet, limit, stats):
    table = torch.zeros(2, 1024, dtype=torch.float16)
    result = (*packet, table)
    stats.update(zero_blocks=0, zero_rows=0, zero_gain=0., zero_diff=0., zero_bytes=0,
                 zero_outside=0, zero_sites=0)
    if len(packet) != 3 or response._size(result) > limit:
        return packet
    base = packet[0][0]
    frozen = codec.frozen_ops
    rot = omitted_side._rotation(frozen, base[0])
    for i, x, basis, f, half_step in _blocks(codec, received, base):
        old = _keys(cache, i)
        error = _keys(original, i) - old
        slope = _fit(x, basis, frozen.rope(error, *rot, inverse=True).flatten(1))
        delta = _write(frozen, rot, old, x, basis, slope).float() - old
        gain = float(_gain(error, delta))
        diff = float(_gain(error.diff(dim=0), delta.diff(dim=0)))
        if not (0 < gain < float("inf") and 0 < diff < float("inf")):
            continue
        table[i].copy_(slope)
        stats["zero_blocks"] += 1
        stats["zero_rows"] += int(delta.ne(0).any(-1).sum())
        stats["zero_gain"] += gain
        stats["zero_diff"] += diff
        stats["zero_outside"] += int(((f * slope.float()).abs() > half_step).sum())
        stats["zero_sites"] += int((received[0][:, 1536*i:1536*i+1024] == 0).sum())
    if not stats["zero_blocks"]:
        return packet
    size = response._size(result)
    if size > limit:
        raise ValueError("zero-symbol table changed serialized size")
    stats["zero_bytes"] = size - stats["first_wire"]
    return result


def apply(codec, received, cache, base, table):
    if (not isinstance(table, torch.Tensor) or table.device.type != "cpu"
            or table.dtype != torch.float16 or table.shape != (2, 1024) or not table.is_contiguous()
            or not torch.isfinite(table).all() or not table.any() or base[0] <= 65
            or any(c is None and table[i].any() for i, c in enumerate(codec.cross))):
        raise ValueError("invalid zero-symbol table")
    frozen = codec.frozen_ops
    rot = omitted_side._rotation(frozen, base[0])
    for i, x, basis, _, _ in _blocks(codec, received, base):
        if not table[i].any():
            continue
        new = _write(frozen, rot, _keys(cache, i), x, basis, table[i].cuda())
        if not torch.isfinite(new).all():
            raise ValueError("nonfinite corrected keys")
        for (key, _), rows in zip(cache[18*i:18*i+18], new.split(8, 1), strict=True):
            key[0, :, 1:-64].copy_(rows.transpose(0, 1))
    return cache


def check(frozen):
    x = torch.tensor([[1., 1.], [2., -1.], [3., 2.]], device="cuda", dtype=torch.float64)
    basis = x[:2].T
    y = x.flip(0)
    design = (x[:, :, None] * basis).transpose(1, 2).reshape(-1, 2)
    gram = design.T @ design
    gram.diagonal().add_(.01 * gram.diagonal().mean())
    expected = torch.linalg.solve(gram, design.T @ y.flatten())
    torch.testing.assert_close(_fit(x, basis, y), expected.half())
    assert not _fit(x, basis, y * 1e10).any()
    assert not _fit(x * 0, basis, y).any()
    assert not _features(x, y.float(), basis.float(), 1.).any()
    assert not _features(x * 0, y.float() * 0, basis.float(), 1.).any()

    m = 129
    z = torch.zeros(m, 3072, device="cuda")
    z[::2, 1024], z[1::2, 1024] = 1, -1
    _, plan = _tree([2, 0, 3, 1, *range(4, m)], [2, 2] + [1] * (m - 4), "cuda")
    received = z, plan + pairing.aligned(plan, "aligned_pair")
    extra = (1., torch.ones(2048, dtype=torch.float16), None, 1.)
    base = (m + 1, 1., None, (None, None, None, None, extra))
    packet = ((base, None), None, None)
    c = torch.zeros(1024, 512, device="cuda")
    u = torch.zeros(1024, 18432, device="cuda")
    c[0, 0], u[0, 0] = 1., .5
    codec = SimpleNamespace(frozen_ops=frozen, cross=[c, None], blocks=[(None, 2., u), None])
    k = torch.zeros(1, 8, m + 1, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.ones_like(k)
    def blank():
        return [(k.clone(), v) for _ in range(36)]
    target = torch.zeros(2, 1024, dtype=torch.float16)
    target[0, 0] = 1
    original = apply(codec, received, blank(), base, target)
    stats = {"first_wire": response._size(packet)}
    cache = blank()
    assert extend(codec, received, original, cache, packet, 1, stats) is packet
    assert extend(codec, received, cache, cache, packet, 1000000, stats) is packet
    result = extend(codec, received, original, cache, packet, 1000000, stats)
    assert stats["zero_blocks"] == 1 and stats["zero_outside"] == m and stats["zero_sites"] == m * 1024
    buf = io.BytesIO()
    torch.save(result, buf)
    assert buf.tell() == stats["first_wire"] + stats["zero_bytes"]
    buf.seek(0)
    wire = torch.load(buf, weights_only=True)
    assert wire[3].equal(result[3]) and wire[3].count_nonzero() == 1
    assert abs(float(wire[3][0, 0]) - 1) < .01
    restored = apply(codec, received, cache, wire[0][0], wire[3])
    direct = apply(codec, received, blank(), base, result[3])
    for (a, b), (truth, _) in zip(restored, direct, strict=True):
        assert a.equal(truth) and b.equal(v) and not a[:, :, 0].any() and not a[:, :, -64:].any()
    for bad in (None, target.float(), target[:, :-1], target * 0, target * torch.nan, target.flip(0)):
        try:
            apply(codec, received, cache, base, bad)
        except ValueError:
            continue
        raise AssertionError("accepted invalid zero-symbol table")
