import math

import torch

from notes.lag_pq import channel, response, signs, value_key


LOG2 = math.log(2)


def _trits(p, r):
    return (p * LOG2 > r).byte() + 2 * (r * .5 > p * LOG2).byte()


def _pack(digits):
    padded = torch.nn.functional.pad(digits, (0, -digits.size(-1) % 5))
    weights = digits.new_tensor([1, 3, 9, 27, 81])
    return (padded.unflatten(-1, (-1, 5)) * weights).sum(-1).byte()


def _unpack(data, m):
    weights = data.new_tensor([1, 3, 9, 27, 81])
    digits = (data[..., None] // weights % 3).flatten(-2)[..., :m]
    return (digits == 1).float() - (digits == 2).float()


def _direction(code, scale):
    return (channel.offsets(code) / channel.STEP).round() * scale.float()


def _update(keys, code, scale):
    middle = keys[:, 1:-signs.DISTANT_TAIL]
    sign = _unpack(code[:, 64:], middle.size(1))
    middle.add_(sign[..., None] * _direction(code[:, :64], scale)[:, None])


def apply(cache, patch):
    n = cache[0][0].size(2)
    m = n - 1 - signs.DISTANT_TAIL
    heads = 8 * len(cache)
    if (n < 448 or not isinstance(patch, tuple) or len(patch) != 3
            or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" for t in patch)
            or any(t.shape != (1, 8, n, 128) or not t.is_cuda or t.dtype != torch.bfloat16
                   for pair in cache for t in pair)):
        raise ValueError("invalid mass packet")
    ids, code, scale = patch
    if (ids.ndim != 1 or ids.dtype != torch.int16 or not 0 < len(ids) <= heads
            or len(ids.unique()) != len(ids) or (ids < 0).any() or (ids >= heads).any()
            or code.dtype != torch.uint8 or code.shape != (len(ids), 64 + (m + 4) // 5)
            or scale.dtype != torch.float16 or scale.shape != (len(ids), 1)
            or not (scale > 0).all() or not torch.isfinite(scale).all()):
        raise ValueError("invalid mass factors")
    basis, digits = code[:, :64], code[:, 64:]
    if (((basis & 15) == 15).any() or (basis >> 4 == 15).any() or (basis == 0x77).all(1).any()
            or (digits >= 243).any() or (m % 5 and (digits[:, -1] >= 3 ** (m % 5)).any())):
        raise ValueError("invalid mass code or padding")
    index, order = ids.long().sort()
    counts = torch.bincount(index // 8, minlength=len(cache)).tolist()
    code, scale = code[order].cuda(), scale[order].cuda()
    for (k, _), idx, data, s in zip(cache, index.cuda().split(counts), code.split(counts),
                                    scale.split(counts), strict=True):
        if len(idx):
            keys = k[0, idx % 8]
            _update(keys, data, s)
            k[0, idx % 8] = keys
    return cache


def _layer(src, dst, queries, positions):
    n = src.size(2)
    q = queries.index_select(2, positions)[0].reshape(8, 256, 128).double() * (128 ** -.5)
    future = torch.arange(n, device=q.device) > positions.repeat(4)[:, None]
    fit = torch.arange(256, device=q.device) % 64 < 48

    def log_probs(keys):
        return (q @ keys.double().mT).masked_fill_(future, -torch.inf).log_softmax(-1)

    truth, base = log_probs(src[0]), log_probs(dst[0])
    p = truth.exp()

    def loss(logp):
        kl = (p * (truth - logp).masked_fill_(future, 0)).sum(-1)
        return kl[:, fit].sum(1), kl[:, ~fit].sum(1)

    rows = slice(1, -signs.DISTANT_TAIL)
    digits = _trits(p[:, fit, rows].sum(1), base[:, fit, rows].exp().sum(1))
    x = q[:, fit]
    gram = x.mT @ x
    diag = gram.diagonal(dim1=-2, dim2=-1)
    diag.add_((.01 * diag.mean(-1, keepdim=True)).clamp_min(1e-6))
    direction = torch.linalg.solve(gram, x.sum(1).unsqueeze(-1)).squeeze(-1) * LOG2
    scale = (direction.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-7).half()
    basis = channel.pack(direction / scale * channel.STEP).cuda()
    code = torch.cat((basis, _pack(digits)), 1)
    error = ((x @ _direction(basis, scale).double().unsqueeze(-1)) - LOG2).square().mean((1, 2))
    trial = dst[0].clone()
    _update(trial, code, scale)
    before, held = loss(base)
    after, later = loss(log_probs(trial))
    metrics = torch.stack((before, after, held, later, error, (digits == 1).sum(1), (digits == 2).sum(1)), 1)
    return code.cpu(), scale.cpu(), metrics.cpu()


def repair(kv, decoded, queries, packet, limit, stats):
    n = kv[0][0].size(2)
    stats.update(mass_heads=0)
    if n < 448 or limit - response._size(packet) < 68 + (n - 320 + 4) // 5:
        return packet
    if any(q.shape != (1, 32, n, 128) for q in queries):
        raise ValueError("expected full prefix queries")
    positions = 320 + (2 * torch.arange(64, device=queries[0].device) + 1) * (n - 384) // 128
    parts = [_layer(src, dst, q, positions)
             for (src, _), (dst, _), q in zip(kv, decoded, queries, strict=True)]
    code, scales, metrics = (torch.cat(items) for items in zip(*parts, strict=True))
    if not torch.isfinite(metrics).all() or not torch.isfinite(scales).all():
        raise ValueError("nonfinite mass proposal")
    before, after, held, later, error, plus, minus = metrics.unbind(1)
    gain = before - after
    result = value_key._allocate(packet, code, scales, gain, limit)
    if result is packet:
        return packet
    ids = result[2][0].long()
    stats.update(mass_heads=len(ids), positive=int(plus[ids].sum()), negative=int(minus[ids].sum()),
                 direction_rmse=float(error[ids].mean().sqrt()), fit_kl=float(before.sum()),
                 fit_after=float(before.sum() - gain[ids].sum()), held_kl=float(held.sum()),
                 held_after=float(held.sum() + (later - held)[ids].sum()))
    return result


def check():
    values = torch.arange(243, device="cuda", dtype=torch.uint8)[:, None]
    signs5 = _unpack(values, 5)
    assert torch.equal(_pack(torch.where(signs5 < 0, 2., signs5).byte()), values)
    assert signs5[1].tolist() == [1, 0, 0, 0, 0] and signs5[162].tolist() == [0, 0, 0, 0, -1]
    p = torch.tensor([0., 0., 1., 1., 2.], device="cuda", dtype=torch.float64)
    assert _trits(p, p.flip(0)).tolist() == [2, 2, 0, 1, 1]
    assert not _trits(p, p * LOG2).any()

    k = torch.zeros(1, 8, 449, 128, device="cuda", dtype=torch.bfloat16)
    target = k.clone()
    target[0, 3, 1] = .0625
    target[0, 3, 2] = -.0625
    target[:, :, 385:] = 100
    q = k.new_ones(1, 32, 449, 128)
    src, dst, packet = [(target, k)], [(k.clone(), k)], (None, None)
    assert repair(src, dst, [q], packet, 1, {}) is packet
    assert repair(dst, dst, [q], packet, 8192, {}) is packet
    assert repair([(k[:, :, :-2], k)], dst, [q], packet, 8192, {}) is packet
    stats = {}
    result = repair(src, dst, [q], packet, 8192, stats)
    assert stats["positive"] == stats["negative"] == stats["mass_heads"] == 1
    assert stats["fit_after"] < stats["fit_kl"] and stats["held_after"] < stats["held_kl"]
    ids, code, scale = result[2]
    assert ids.tolist() == [3] and code.shape == (1, 90)
    q[:, :, 369:385] = -1
    other = {}
    flipped = repair(src, dst, [q], packet, 8192, other)
    torch.testing.assert_close(flipped[2], result[2], rtol=0, atol=0)
    assert other["fit_after"] == stats["fit_after"]
    q[:, :, 320:369] = 0
    assert repair(src, dst, [q], packet, 8192, {}) is packet
    q[:, :, 320:369, ::2] = 1
    q[:, :, 320:369, 1::2] = -1
    assert repair(src, dst, [q], packet, 8192, {}) is packet
    apply(dst, result[2])
    changed = dst[0][0]
    assert (changed[0, 3, 1] > 0).all() and (changed[0, 3, 2] < 0).all()
    assert not changed[:, :, 3:].any() and not changed[:, :, 0].any() and not k.any()
    duplicate = tuple(t.repeat_interleave(2, dim=0) for t in result[2])
    invalid = [duplicate, (ids + 5, code, scale), (ids, code, -scale), (ids, code, scale * torch.inf)]
    for col, value in ((0, 15), (0, 240), (64, 243), (-1, 81), (slice(0, 64), 0x77)):
        bad = code.clone()
        bad[:, col] = value
        invalid.append((ids, bad, scale))
    for patch in invalid:
        try:
            apply(dst, patch)
        except ValueError:
            continue
        raise AssertionError("accepted invalid mass packet")
