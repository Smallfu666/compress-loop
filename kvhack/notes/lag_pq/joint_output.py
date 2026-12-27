"""Fit eight value contrasts together through the layer's output projection."""

import io

import torch

from notes.lag_pq import response, support


def _contrast(v):
    middle = v[0, :, 1:-64].float()
    return middle - middle.mean(1, keepdim=True)


def _write(v, contrast, slope):
    return (v[0, :, 1:-64].float() + slope.float()[:, None, None] * contrast).bfloat16()


def _project(read, weight):
    # Preserve the KV head axis until after summing its four query heads.
    grouped = read.reshape(8, 4, 64, 128).transpose(1, 2).flatten(2)
    return grouped @ weight


def _fit(design, error, isolated):
    x = design[:, :32].flatten(1).double()
    residual = error[:, :32].flatten(1).double()
    gram = x @ x.T
    diagonal = gram.diagonal()
    ridge = .01 * diagonal.mean()
    ridge = torch.where(ridge > 0, ridge, torch.ones_like(ridge))
    if isolated:
        slopes = (x * residual).sum(1) / (diagonal + ridge)
    else:
        system = gram + torch.eye(8, device=x.device, dtype=x.dtype) * ridge
        slopes, info = torch.linalg.solve_ex(system, x @ residual.sum(0))
        slopes = slopes.masked_fill(info != 0, 0)
    return (slopes / (4 * slopes.abs().max()).clamp_min(1)).half()


def _layer(original, decoded, query, projection, compare=False):
    key, value = original
    k, v = decoded
    q = query[:, :, -64:]
    weights = projection.T.float().reshape(8, 512, -1)
    truth = support._logits(key, q, 64).softmax(-1) @ value[0].float()
    attention = support._logits(k, q, 64).softmax(-1)
    error = _project(truth - attention @ v[0].float(), weights)
    middle = attention[:, :, 1:-64]
    contrast = _contrast(v)
    design = _project(middle @ contrast, weights)
    target = error.sum(0)
    before = target.double().square().sum(1)

    def evaluate(slope):
        rounded = _write(v, contrast, slope)
        delta = rounded.float() - v[0, :, 1:-64].float()
        after = target - _project(middle @ delta, weights).sum(0)
        return before - after.double().square().sum(1), delta.ne(0).any(-1).sum()

    joint = _fit(design, error, False)
    gain, rows = evaluate(joint)
    if compare:
        separate = _fit(design, error, True)
        other, _ = evaluate(separate)
        return torch.stack((before[-24:].sum(), gain[-24:].sum(), other[-24:].sum(),
                            (separate != joint).sum()))
    metrics = torch.stack((gain[:32].sum(), gain[-24:].sum(), (gain[-24:] > 0).sum(), rows))
    return joint, metrics


def compare(original, cache, queries, model):
    rows = [_layer(a, b, q, layer.self_attn.o_proj.weight, compare=True)
            for a, b, q, layer in zip(original, cache, queries, model.model.layers, strict=True)]
    totals = torch.stack(rows).sum(0).cpu()
    assert torch.isfinite(totals).all()
    return dict(zip(("held_loss", "joint_gain", "isolated_gain", "different_slopes"), totals.tolist(), strict=True))


def extend(original, cache, queries, projections, packet, limit, stats):
    slopes = torch.zeros(len(cache), 8, dtype=torch.float16)
    result = (*packet, slopes)
    stats.update(output_layers=0, output_rows=0, output_gain=0., output_fit=0., output_wins=0, output_bytes=0)
    if len(packet) != 3 or response._size(result) > limit:
        return packet
    fits = [_layer(a, b, q, w) for a, b, q, w in zip(original, cache, queries, projections, strict=True)]
    values, metrics = (torch.stack(parts).cpu() for parts in zip(*fits, strict=True))
    fit, held, wins, rows = metrics.T
    keep = (fit > 0) & (held > 0) & (wins >= 13) & (rows > 0)
    keep &= torch.isfinite(metrics).all(1) & torch.isfinite(values).all(1)
    if not keep.any():
        return packet
    slopes[keep] = values[keep]
    size = response._size(result)
    if size > limit:
        return packet
    stats.update(output_layers=int(keep.sum()), output_rows=int(rows[keep].sum()),
                 output_gain=float(held[keep].sum()), output_fit=float(fit[keep].sum()),
                 output_wins=int(wins[keep].sum()), output_bytes=size - stats["first_wire"])
    return result


def apply(cache, slopes):
    if (not isinstance(slopes, torch.Tensor) or slopes.device.type != "cpu"
            or slopes.dtype != torch.float16 or slopes.shape != (len(cache), 8)
            or not slopes.is_contiguous() or not (slopes.abs() <= .25).all() or not slopes.any()):
        raise ValueError("invalid joint output slopes")
    for (_, v), slope in zip(cache, slopes.cuda(), strict=True):
        v[0, :, 1:-64].copy_(_write(v, _contrast(v), slope))
    if not torch.stack([torch.isfinite(v).all() for _, v in cache]).all():
        raise ValueError("nonfinite corrected values")
    return cache


def check():
    k = torch.zeros(1, 8, 193, 128, device="cuda", dtype=torch.bfloat16)
    k[:, :, 1, 0] = 128
    v = torch.zeros_like(k)
    v[:, :2, 1, 0], v[:, :2, 2, 0] = 1, -1
    q = torch.ones(1, 32, 64, 128, device=k.device, dtype=k.dtype)
    w = torch.zeros(2, 4096, device=k.device)
    w[0, 0], w[0, 512], w[1, 512] = 1, 1, 1
    x = v.clone()
    x[:, 0] *= 1.125
    x[:, 1] *= .875
    # A residual outside head zero's contrast can be represented by the other head.
    w[1, 1] = 1
    x[:, 0, 1, 1] = -.0625
    _, gain, other, different = _layer((k, x), (k, v), q, w, compare=True)
    assert gain > other and different == 2
    packet = (None, None, None)
    stats = {"first_wire": response._size(packet)}
    args = ([(k, x)], [(k, v)], [q], [w])
    assert extend(*args, packet, 1, stats) is packet
    assert extend(*args, packet[:2], 8192, stats) == packet[:2]
    assert extend([(k, x)], [(k, v * 0)], [q], [w], packet, 8192, stats) is packet
    candidate = extend(*args, packet, 8192, stats)
    assert stats["output_layers"] == 1 and stats["output_rows"] == 4 and stats["output_wins"] == 24
    buf = io.BytesIO()
    torch.save(candidate, buf)
    assert buf.tell() == stats["first_wire"] + stats["output_bytes"]
    buf.seek(0)
    slopes = torch.load(buf, weights_only=True)[3]
    (new_k, new_v), = apply([(k.clone(), v.clone())], slopes)
    assert torch.equal(new_k, k) and torch.equal(new_v[:, 2:], v[:, 2:])
    assert torch.equal(new_v[:, :, 0], v[:, :, 0]) and torch.equal(new_v[:, :, -64:], v[:, :, -64:])
    assert (new_v != v).any(-1).sum() == 4 and slopes.count_nonzero() == 2
    for bad in (None, slopes.float(), slopes[:, :7], slopes * 0, slopes * 4, slopes * torch.nan):
        try:
            apply([(k, v)], bad)
        except ValueError:
            continue
        raise AssertionError("invalid slope accepted")
