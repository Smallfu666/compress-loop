"""Rank-one value repair penalized by variance under the decoded attention."""
import torch

from notes.lag_pq import channel, response, support, value_key


def _directions(code):
    return (channel.offsets(code.cuda()) / channel.STEP).round()


def _restore(v, directions, scale):
    factors = directions.clone()
    factors[:, 1] *= scale.float()[:, None]
    return response._update(value_key._center(v), v[0, :, 1:-64], factors)


def apply(cache, patch):
    n = cache[0][1].size(2)
    heads = 8 * len(cache)
    if (n < 193 or not isinstance(patch, tuple) or len(patch) != 3
            or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" for t in patch)
            or any(t.shape != (1, 8, n, 128) or not t.is_cuda or t.dtype != torch.bfloat16
                   for pair in cache for t in pair)):
        raise ValueError("invalid route variance packet")
    ids, code, scales = patch
    if (ids.ndim != 1 or ids.dtype != torch.int16 or not 0 < len(ids) <= heads
            or len(ids.unique()) != len(ids) or (ids < 0).any() or (ids >= heads).any()
            or code.dtype != torch.uint8 or code.shape != (len(ids), 2, 64)
            or ((code & 15) == 15).any() or (code >> 4 == 15).any() or (code == 0x77).all(-1).any()
            or scales.dtype != torch.float16 or scales.shape != (len(ids),)
            or not (scales > 0).all() or not torch.isfinite(scales).all()):
        raise ValueError("invalid route variance factors")
    dense = torch.zeros(heads, 2, 128, device="cuda")
    step = torch.zeros(heads, device="cuda")
    index = ids.long().cuda()
    dense[index], step[index] = _directions(code), scales.cuda().float()
    for layer in (ids.long() // 8).unique().tolist():
        v = cache[layer][1]
        group = slice(8 * layer, 8 * (layer + 1))
        v[0, :, 1:-64].copy_(_restore(v, dense[group], step[group]))
    return cache


def _fit(h, p, residual):
    # The variance penalty replaces the mixed Gram with a row-weighted Gram.
    gram = h.mT @ (h * p.mean(1)[:, :, None])
    cross = (p @ h).mT @ residual / p.size(1)
    factors = value_key._directions(gram, cross)
    peak = factors.abs().amax(-1, keepdim=True)
    code = channel.pack(factors / peak.clamp_min(1e-20) * (7 * channel.STEP))
    directions = _directions(code)
    a, b = directions.unbind(1)
    num = ((a[:, None] @ cross).squeeze(1) * b).sum(1)
    denom = ((a[:, None] @ gram).squeeze(1) * a).sum(1) * b.square().sum(1)
    scale = (num / denom.clamp_min(1e-20)).half()
    scale = torch.where((denom > 0) & (scale > 0) & scale.isfinite(), scale, 0.)
    return code, directions, scale


def _metrics(p, residual, delta):
    change = p @ delta
    cost = (p @ delta.square().sum(-1, keepdim=True)).squeeze(-1)
    gain = 2 * (residual * change).sum(-1) - cost
    values = torch.stack((residual.square().sum(-1), (residual - change).square().sum(-1), gain), 1)
    return torch.stack([part.double().sum(-1) for part in values.split((128, 64, 64), -1)], -1)


def _layer(source, decoded, query):
    def probs(k):
        p = support._logits(k, query[:, :, -64:], 64).softmax(-1)
        return p.view(8, 4, 64, -1).transpose(1, 2).flatten(1, 2)

    k, v = decoded
    q = probs(k)
    residual = probs(source[0]) @ source[1][0].float() - q @ v[0].float()
    middle = q[:, :, 1:-64]
    code, directions, scale = _fit(value_key._center(v), middle[:, :128], residual[:, :128])
    delta = _restore(v, directions, scale).float() - v[0, :, 1:-64].float()
    return code, scale.cpu(), _metrics(middle, residual, delta).cpu()


def repair(kv, decoded, queries, packet, limit, stats):
    parts = [_layer(a, b, q) for a, b, q in zip(kv, decoded, queries, strict=True)]
    code, scales, metrics = (torch.cat(items) for items in zip(*parts, strict=True))
    if not torch.isfinite(metrics).all():
        raise ValueError("nonfinite route variance metrics")
    before, after, gain = metrics.unbind(1)
    score = torch.minimum(.5 * gain[:, 0], gain[:, 1])
    result = value_key._allocate(packet, code, scales, score, limit)
    ids = result[2][0].long() if result is not packet else []
    total = before.sum(0)
    stats.update(route_heads=len(ids), full_before=total.tolist(),
                 full_after=(total + (after - before)[ids].sum(0)).tolist(),
                 robust_gain=gain[ids].sum(0).tolist())
    return result


def check():
    # A mixed readout can improve even when the correction relies on cancellation.
    p = torch.full((1, 256, 2), .5, device="cuda", dtype=torch.float64)
    residual = torch.ones(1, 256, 1, device="cuda", dtype=torch.float64)
    delta = p.new_tensor([[[3.], [-1.]]])
    before, after, gain = _metrics(p, residual, delta)[0]
    assert before.tolist() == [128, 64, 64] and not after.any()
    torch.testing.assert_close(gain, -3 * before)
    k = torch.zeros(1, 8, 193, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    v[0, 3, 1:3, 0] = k.new_tensor([1, -1])
    k[0, 3, 1, 0] = k[0, 3, 2, 1] = 128
    k[0, 3, -1, 0] = 512
    target = v.clone()
    target[0, 3, 1, 1] = .5
    q = k.new_zeros(1, 32, 64, 128)
    q[0, 12:16, :, 0] = 128
    source, dst, packet = [(k, target)], [(k, v)], (None, None)
    stats = {}
    trial = repair(source, dst, [q], packet, 8192, stats)
    ids, code, scales = trial[2]
    assert ids.tolist() == [3] and stats["full_before"] == [32., 16., 15.]
    assert min(stats["robust_gain"]) > 0
    assert repair(dst, dst, [q], packet, 8192, {}) is packet
    assert repair(source, dst, [q], packet, response._size(trial) - 1, {}) is packet
    q[0, 12:16, 48:, :2] = k.new_tensor([0, 128])
    same = repair(source, dst, [q], packet, 8192, stats)
    torch.testing.assert_close(same[2], trial[2], rtol=0, atol=0)
    assert stats["robust_gain"][2] < 0
    q[0, 12:16, 32:48, :2] = k.new_tensor([0, 128])
    assert repair(source, dst, [q], packet, 8192, {}) is packet
    new_k, new_v = apply([(k.clone(), v.clone())], trial[2])[0]
    assert torch.equal(new_k, k) and torch.equal(new_v[:, :, :1], v[:, :, :1])
    assert torch.equal(new_v[:, :, -64:], v[:, :, -64:])
    assert abs(float(new_v[0, 3, 1, 1]) - .5) < .01 and new_v[0, 3, 2, 1] < 0
    for bad in ((ids + 8, code, scales), (-ids, code, scales), (ids, code | 15, scales),
                (ids, code | 240, scales), (ids, code[:, :1], scales), (ids, code, scales * 0),
                (ids, torch.full_like(code, 0x77), scales), (ids, code, scales * torch.nan),
                (ids.repeat(2), code.repeat(2, 1, 1), scales.repeat(2))):
        try:
            apply(dst, bad)
        except ValueError:
            continue
        raise AssertionError("accepted malformed route variance patch")
