"""One prefix-fitted pre-RoPE key correction per KV head."""
import torch

from notes.lag_pq import channel, moments, response, signs, support


def _center(v):
    x = v[0, :, 1:-64].float()
    return x - x.mean(1, keepdim=True)


def _directions(gram, cross):
    """Add ridge to gram in place and solve the rank-one regression."""
    diag = gram.diagonal(dim1=-2, dim2=-1)
    diag.add_((.01 * diag.mean(-1, keepdim=True)).clamp_min(1e-6))
    lower = torch.linalg.cholesky(gram)
    c = torch.linalg.solve_triangular(lower, cross, upper=False)
    normal = c.mT @ c
    start = normal.diagonal(dim1=-2, dim2=-1).argmax(-1)
    b = torch.eye(128, device=gram.device)[start, :, None]
    for _ in range(12):
        b = torch.nn.functional.normalize(normal @ b, dim=1)
    a = torch.linalg.solve_triangular(lower.mT, c @ b, upper=True)
    return torch.cat((a.view(len(a), -1, 128), b.mT), 1)


def _fit(x, y):
    m = x.size(1)
    factors = _directions((x.mT @ x) / m, (x.mT @ y) / m)
    scales = (factors.abs().amax(-1) / 7).clamp_min(1e-7).half()
    code = channel.pack(factors / scales.float()[..., None] * channel.STEP)
    return code, scales.cpu()


def _unpack(frozen, code, scales):
    return frozen.unpack_matrix((code.cuda().flatten(0, 1), scales.cuda().reshape(-1, 1))).view(*code.shape[:2], 128)


def _restore(frozen, rot, k, x, factors):
    a, b = factors.unbind(1)
    delta = (x * a[:, None]).sum(-1, keepdim=True) * b[:, None]
    return (k.float() + frozen.rope(delta, *rot)).bfloat16()


def _rotation(frozen, cache):
    return tuple(t[:, :-64] for t in moments._rotation(frozen, cache))


def apply(frozen, cache, patch):
    n = cache[0][0].size(2)
    heads = 8 * len(cache)
    if (n < 193 or not isinstance(patch, tuple) or len(patch) != 3
            or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" for t in patch)
            or any(t.shape != (1, 8, n, 128) or not t.is_cuda or t.dtype != torch.bfloat16
                   for pair in cache for t in pair)):
        raise ValueError("invalid value-key packet")
    ids, code, scales = patch
    if (ids.ndim != 1 or ids.dtype != torch.int16 or not 0 < len(ids) <= heads
            or len(ids.unique()) != len(ids) or (ids < 0).any() or (ids >= heads).any()
            or code.dtype != torch.uint8 or code.shape != (len(ids), 2, 64)
            or ((code & 15) == 15).any() or (code >> 4 == 15).any() or (code == 0x77).all(-1).any()
            or scales.dtype != torch.float16 or scales.shape != (len(ids), 2)
            or not (scales > 0).all() or not torch.isfinite(scales).all()):
        raise ValueError("invalid value-key factors")
    dense = torch.zeros(heads, 2, 128, device="cuda")
    dense[ids.long().cuda()] = _unpack(frozen, code, scales)
    rot = _rotation(frozen, cache)
    for (k, v), factors in zip(cache, dense.split(8), strict=True):
        middle = k[0, :, 1:-64]
        middle.copy_(_restore(frozen, rot, middle, _center(v), factors))
    return cache


def _propose(frozen, rot, source, decoded, query):
    k, v = decoded
    cur = k[0, :, 1:-64]
    truth = source[0, :, 1:-64].float()
    x = _center(v)
    residual = truth - cur.float()
    code, scales = _fit(x, frozen.rope(residual, *rot, inverse=True))
    trial = k.clone()
    new = trial[0, :, 1:-64]
    new.copy_(_restore(frozen, rot, cur, x, _unpack(frozen, code, scales)))
    before = residual.square().sum((1, 2))
    after = (truth - new.float()).square().sum((1, 2))
    q = query[:, :, -16:]
    logits = support._logits(source, q, 16)
    top, winner = logits.max(-1)
    unique = top > logits.scatter_(-1, winner[..., None], -torch.inf).amax(-1)
    eligible = unique & (winner > 0) & (winner < k.size(2) - signs.DISTANT_TAIL)
    hits = [(eligible & (support._logits(t, q, 16).argmax(-1) == winner)).sum(1) for t in (k, trial)]
    return code, scales, torch.stack((before, after, eligible.sum(1), *hits), 1).cpu()


def _allocate(packet, code, scales, gain, limit, offset=0):
    order = gain.argsort(descending=True, stable=True)
    order = order[gain[order] > 0]
    lo, hi = 0, len(order)
    result = packet
    while lo < hi:
        mid = (lo + hi + 1) // 2
        ids = order[:mid]
        trial = (*packet, ((ids + offset).short(), code[ids], scales[ids]))
        if response._size(trial) <= limit:
            lo, result = mid, trial
        else:
            hi = mid - 1
    return result


def repair(frozen, kv, decoded, queries, packet, limit, stats):
    rot = _rotation(frozen, decoded)
    layers = [_propose(frozen, rot, k, pair, q)
              for (k, _), pair, q in zip(kv, decoded, queries, strict=True)]
    code, scales, metrics = (torch.cat(parts) for parts in zip(*layers, strict=True))
    if not torch.isfinite(metrics).all() or not torch.isfinite(scales).all():
        raise ValueError("nonfinite value-key proposal")
    before, after, held, hits, updated = metrics.double().unbind(1)
    gain = before - after
    result = _allocate(packet, code, scales, gain, limit)
    ids = result[2][0].long() if result is not packet else []
    stats.update(vk_heads=len(ids), error_before=float(before.sum()), error_after=float(before.sum() - gain[ids].sum()),
                 held=int(held.sum()), hits_before=int(hits.sum()), hits_after=int(hits.sum() + (updated - hits)[ids].sum()))
    return result


def check(frozen):
    k = torch.zeros(1, 8, 195, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.full_like(k, 3)
    v[0, 2, 1:66, 0] = 4
    v[0, 2, 66:-64, 0] = 2
    truth = k.clone()
    angle = torch.arange(1, 131, device="cuda").float()
    sign = (v[0, 2, 1:-64, 0].float() - 3)
    truth[0, 2, 1:-64, 0] = sign * angle.cos()
    truth[0, 2, 1:-64, 64] = sign * angle.sin()
    truth[0, 1, 1:-64, 0] = 1
    packet, stats = (None, None), {}
    dst = [(k.clone(), v)]
    result = repair(frozen, [(truth, k)], dst, [k.new_zeros(1, 32, 64, 128)], packet, 8192, stats)
    ids, code, scales = result[2]
    assert ids.tolist() == [2] and stats["error_after"] < stats["error_before"]
    assert _allocate(packet, code, scales, torch.tensor([-1.]), 8192) is packet
    assert _allocate(packet, code, scales, torch.ones(1), response._size(result) - 1) is packet
    saved = v.clone()
    (new, value), = apply(frozen, dst, result[2])
    assert torch.equal(value, saved) and torch.equal(new[0, 1], k[0, 1])
    assert torch.equal(new[:, :, :1], k[:, :, :1]) and torch.equal(new[:, :, -64:], k[:, :, -64:])
    torch.testing.assert_close(new[0, 2], truth[0, 2], rtol=0, atol=.01)
    for bad in ((ids + 8, code, scales), (-ids, code, scales), (ids, code | 15, scales),
                (ids, code | 240, scales), (ids, code[:, :1], scales), (ids, code, scales * 0),
                (ids, code, -scales), (ids, code, scales * torch.nan),
                (ids.repeat(2), code.repeat(2, 1, 1), scales.repeat(2, 1))):
        try:
            apply(frozen, dst, bad)
        except ValueError:
            continue
        raise AssertionError("accepted malformed value-key patch")
