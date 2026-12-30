"""Use the within-token component of decoded K0 to predict later key residuals."""

import hashlib
import io

import torch

from notes.lag_pq import lexical_v0


def _center(frozen, key, layout, phase):
    rows, lengths, groups = layout
    x = frozen.rope(key[0].transpose(0, 1)[rows].float(), *phase, inverse=True)
    return x - torch.segment_reduce(x, "mean", lengths=lengths)[groups]


def _features(frozen, block, key, layout):
    _, scale, basis = block[:3]
    if (basis.shape != (1024, 18 * 1024) or scale.numel() != 18 * 1024
            or not (scale.isfinite() & (scale > 0)).all() or not basis.isfinite().all()):
        raise ValueError("invalid first key block")
    scale = scale.float().reshape(18, 1024)
    phase = tuple(x[layout[0]] for x in frozen.rope_cos_sin(key.size(2), 128, key.device))
    source = _center(frozen, key, layout, phase)
    latent = (source.flatten(1) / scale[0]) @ basis[:, :1024].T
    return phase, source, latent, basis, scale


def _direction(frozen, features, layer):
    phase, _, latent, basis, scale = features
    x = latent @ basis[:, layer * 1024:(layer + 1) * 1024]
    return frozen.rope((x * scale[layer]).view(-1, 8, 128), *phase)


def _write(old, direction, slope):
    return (old + direction * slope.float().unsqueeze(-1)).bfloat16()


def _sums(x, fold):
    rows = x.sum(-1, dtype=torch.float64)
    return torch.stack([rows.masked_fill((fold != f)[:, None], 0).sum(0) for f in (0, 1)])


def _fit(old, error, direction, fold, control=False):
    dot = _sums(error * direction, fold)
    energy = _sums(direction.square(), fold)

    def slope(num, den):
        raw = num / den.clamp_min(1e-12)
        return raw.clamp(-2 if control else 0, 2).masked_fill(den <= 1e-12, 0).half()

    def gain(change):
        return _sums(change * (2 * error - change), fold)

    # Each row receives the slope trained on the other whole-token fold.
    held = slope(dot, energy).flip(0)[fold]
    transfer = gain(_write(old, direction, held).float() - old)
    if control:
        return transfer
    code = slope(dot.sum(0), energy.sum(0))
    change = _write(old, direction, code).float() - old
    return transfer, code, gain(change), (change != 0).sum((0, 2)), (dot < 0).sum(0)


def _select(cross, control, actual):
    return ((cross > 0).all(0) & (cross.sum(0) > control.sum(0)) & (actual > 0).all(0))


def _validate(code):
    if (not isinstance(code, torch.Tensor) or code.layout != torch.strided or code.device.type != "cpu"
            or code.shape != (17, 8) or code.dtype != torch.float16 or not code.is_contiguous()
            or code.untyped_storage().nbytes() != 272 or not ((code >= 0) & (code <= 2)).all()
            or not code.any()):
        raise ValueError("invalid layer-zero key slopes")


def apply(frozen, block, cache, body, code):
    _validate(code)
    key = cache[0][0]
    layout = lexical_v0._groups(body, key)
    if len(layout[1]) < 4:
        raise ValueError("too few key groups")
    rows = layout[0]
    features = _features(frozen, block, key, layout)
    slopes = code.to(key.device)
    checks = []
    for layer in range(1, 18):
        k = cache[layer][0][0].transpose(0, 1)
        old = k[rows].float()
        result = _write(old, _direction(frozen, features, layer), slopes[layer - 1])
        checks.append(result.isfinite().all())
        k[rows] = result
    if not torch.stack(checks).all():
        raise ValueError("nonfinite projected key")
    return cache


def repair(frozen, block, kv, decoded, packet, limit, stats):
    key = decoded[0][0]
    layout = lexical_v0._groups(packet[0], key)
    rows, lengths, groups = layout
    stats.update(token_groups=len(lengths), group_rows=len(rows), eligible=0, projected_heads=0,
                 negative_fits=0, changed_k=0, true_contrast=0., decoded_contrast=0., source_sse=0.,
                 cross_a=0., cross_b=0., control_a=0., control_b=0., sent_cross_a=0., sent_cross_b=0.,
                 sent_control=0., gain_a=0., gain_b=0., physical_gain=0., wire_sha256=stats["inner_sha256"])
    if len(lengths) < 4:
        return packet
    features = _features(frozen, block, key, layout)
    phase, source = features[:2]
    stats.update(true_contrast=float(_center(frozen, kv[0][0], layout, phase).square().sum()),
                 decoded_contrast=float(source.square().sum()))
    if not source.any():
        return packet
    fold = groups % 2
    metrics = []
    for layer in range(1, 18):
        k = decoded[layer][0]
        old = k[0].transpose(0, 1)[rows].float()
        error = kv[layer][0][0].transpose(0, 1)[rows].float() - old
        control = frozen.rope(_center(frozen, k, layout, phase), *phase)
        ordinary = _fit(old, error, control, fold, control=True)
        cross, code, actual, changes, negative = _fit(old, error, _direction(frozen, features, layer), fold)
        metrics.append(torch.stack((*cross, *ordinary, *actual, code, changes, negative,
                                    error.square().sum((0, 2), dtype=torch.float64))))
    data = torch.stack(metrics, dim=1).cpu()
    if not data.isfinite().all():
        raise ValueError("nonfinite key fit")
    cross, ordinary, actual = data[:2], data[2:4], data[4:6]
    slopes, changes, negative, sse = data[6:]
    selected = _select(cross, ordinary, actual)
    stats.update(eligible=int(selected.sum()), negative_fits=int(negative.sum()), source_sse=float(sse.sum()),
                 cross_a=float(cross[0].sum()), cross_b=float(cross[1].sum()),
                 control_a=float(ordinary[0].sum()), control_b=float(ordinary[1].sum()))
    if not selected.any():
        return packet
    code = slopes.masked_fill(~selected, 0).half().contiguous()
    _validate(code)
    result = (*packet, code)
    buf = io.BytesIO()
    torch.save(result, buf)
    if buf.tell() > limit:
        return packet
    stats.update(projected_heads=int(selected.sum()), changed_k=int(changes[selected].sum()),
                 sent_cross_a=float(cross[0][selected].sum()), sent_cross_b=float(cross[1][selected].sum()),
                 sent_control=float(ordinary[:, selected].sum()), gain_a=float(actual[0][selected].sum()),
                 gain_b=float(actual[1][selected].sum()), physical_gain=float(actual[:, selected].sum()),
                 wire_sha256=hashlib.sha256(buf.getbuffer()).hexdigest())
    return result


def protected(before, after, packet, stats):
    rows = lexical_v0._groups(packet[0], before[0][0])[0]
    mask = torch.zeros(before[0][0].size(2), dtype=torch.bool, device=rows.device)
    mask[rows] = True
    counts = []
    for layer, ((k, v), (new, value)) in enumerate(zip(before, after, strict=True)):
        assert torch.equal(v, value)
        if 1 <= layer <= 17:
            assert torch.equal(k[:, :, ~mask], new[:, :, ~mask])
            counts.append((k != new).sum((0, 2, 3)))
        else:
            assert torch.equal(k, new)
    changed = torch.stack(counts).cpu()
    assert int(changed.sum()) == stats["changed_k"]
    assert int((changed > 0).sum()) == stats["projected_heads"]
    if len(packet) == 3:
        assert torch.equal(changed > 0, packet[2] > 0)


def verify(kv, before, restored, stats):
    gains = []
    for (truth, _), (old, _), (new, _) in zip(kv[1:18], before[1:18], restored[1:18], strict=True):
        diff = new.double() - old.double()
        gains.append((diff * (2 * truth.double() - new.double() - old.double())).sum())
    torch.testing.assert_close(float(torch.stack(gains).sum()), stats["physical_gain"], atol=1e-7, rtol=1e-6)


def check(frozen):
    # One noiseless mode has positive, not negative, projection attenuation.
    a, b = .6, .8
    delta = b * a * a * b
    assert abs(b*b + delta - .8704) < 1e-8 and abs(1 - b*b - delta) < abs(1 - b*b + delta)
    fold = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1], device="cuda")
    direction = torch.ones(8, 1, 1, device="cuda")
    old = torch.ones_like(direction)
    zero = torch.zeros_like(direction)
    for error in (direction, (1 - 2 * fold[:, None, None]).float(), direction * 1e-6):
        cross, code, gain, _, _ = _fit(old, error, direction, fold)
        ordinary = _fit(old, error, zero, fold, control=True)
        assert bool(_select(cross, ordinary, gain)) == (error is direction)
        assert not _select(cross, cross, gain).any()
    assert not _fit(old, direction, zero, fold)[1].any()
    assert (_fit(old, -direction, direction, fold, control=True) > 0).all()
    code = torch.ones(17, 8, dtype=torch.float16)
    for bad in (code.T, code.float(), code * 0, -code, code * 3, code * torch.nan,
                torch.ones(18, 8, dtype=torch.float16)[:17]):
        try:
            _validate(bad)
        except ValueError:
            continue
        raise AssertionError("accepted invalid slopes")
    order = torch.tensor([0, 5, 128, 2, 7, 4, 1, 3, 6, *range(8, 128), *range(129, 192)], dtype=torch.int16)
    sizes = torch.tensor([3, 2, 2, 2] + [1] * 183, dtype=torch.int16)
    body = ((193, None, None, (torch.zeros_like(order), order, sizes)),)
    key = torch.zeros(1, 8, 193, 128, dtype=torch.bfloat16, device="cuda")
    rows, lengths, groups = lexical_v0._groups(body, key)
    assert rows.tolist() == [1, 6, 3, 8, 5, 2, 4, 7] and lengths.tolist() == [2]*4
    assert groups.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    block = None, torch.ones(18432, device="cuda"), torch.zeros(1024, 18432, device="cuda")
    block[2][0, 0] = .6
    block[2][0, 1024] = .8
    cache = [(key.clone(), key) for _ in range(36)]
    stats = dict(inner_sha256="empty")
    packet = body, None
    assert repair(frozen, block, cache, cache, packet, 10000, stats) is packet
    cache[0][0][0, 0, rows, 0] = 1
    cache[0][0][0, 0, rows, 64] = 1
    code.zero_()
    code[0, 0] = 1
    truth = apply(frozen, block, [(k.clone(), v) for k, v in cache], body, code)
    assert truth[1][0].any()
    assert repair(frozen, block, truth, cache, packet, 1, stats) is packet and stats["eligible"] == 1
    wire = repair(frozen, block, truth, cache, packet, 10000, stats)
    assert (wire[2] > 0).equal(code > 0) and abs(wire[2][0, 0].item() - 1) < .01
    restored = apply(frozen, block, [(k.clone(), v) for k, v in cache], body, wire[2])
    protected(cache, restored, wire, stats)
    verify(truth, cache, restored, stats)
    replay = apply(frozen, block, [(k.clone(), v) for k, v in cache], body, wire[2])
    assert torch.equal(restored[1][0], replay[1][0])
