import hashlib
import io

import torch

from notes.lag_pq import mass, response, signs


def apply(cache, patch):
    n = cache[0][1].size(2)
    m = n - 65
    if (m <= 0 or not isinstance(patch, tuple) or len(patch) != 2
            or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" for t in patch)
            or any(t.shape != (1, 8, n, 128) or not t.is_cuda or t.dtype != torch.bfloat16
                   for pair in cache for t in pair)):
        raise ValueError("invalid ternary V packet")
    ids, data = patch
    if (ids.ndim != 1 or ids.dtype != torch.int16 or not 0 < len(ids) <= 8 * len(cache)
            or (ids < 0).any() or (ids >= 8 * len(cache)).any() or len(ids.unique()) != len(ids)
            or data.dtype != torch.uint8 or data.shape != (len(ids), 18 + (m + 4) // 5)):
        raise ValueError("invalid ternary V heads")
    digits = data[:, 18:]
    if ((digits >= 243).any() or (m % 5 and (digits[:, -1] >= 3 ** (m % 5)).any())):
        raise ValueError("invalid trits or padding")
    index, order = ids.long().sort()
    dirs = signs.unpack(data[order, :18].contiguous())
    if (dirs[:, 0] == 0).any():
        raise ValueError("zero ternary V scale")
    coeff = mass._unpack(digits[order].cuda(), m)
    counts = torch.bincount(index // 8, minlength=len(cache)).tolist()
    for (_, v), heads, c, u in zip(cache, index.cuda().split(counts), coeff.split(counts),
                                    dirs.split(counts), strict=True):
        if len(heads):
            rows = v[0, heads % 8, 1:-64]
            v[0, heads % 8, 1:-64] = (rows.float() + c[..., None] * u[:, None]).bfloat16()
    return cache


def _fit(p, y, error, values):
    peak = y.square().sum(-1).argmax(1)
    u = y[torch.arange(len(y), device=y.device), peak, :, None]
    gram = y.mT @ y
    for _ in range(4):
        u = torch.nn.functional.normalize(gram @ u, dim=1)
    u = torch.where(u >= 0, 1., -1.)
    c = -(error @ u).sign()
    read = p @ c
    denom = read.square().sum(1)
    step = (-(read * (y @ u)).sum(1) / (128 * denom)).half()
    step = torch.where((denom > 0) & (step > 0) & step.isfinite(), step, 0.)
    direction = u.squeeze(-1) * step.float()
    delta = (values + c * direction[:, None]).bfloat16().float() - values
    keep = ((2 * error + delta) * delta).sum(-1, keepdim=True) < 0
    return direction, (c * keep).squeeze(-1), delta * keep


def _layer(source, decoded, query):
    k, v = (t[0].float() for t in source)
    kh, vh = (t[0].float() for t in decoded)
    n = k.size(1)
    # Flatten in time order so each split contains all four GQA heads.
    q = query[0, :, -64:].reshape(8, 4, 64, 128).transpose(1, 2).reshape(8, 256, 128).float()
    q *= 128 ** -.5
    future = torch.arange(n, device=q.device) > torch.arange(n - 64, n, device=q.device).repeat_interleave(4)[:, None]

    def probs(keys):
        return (q @ keys.mT).masked_fill_(future, -torch.inf).softmax(-1)

    p = probs(kh)
    error = vh - v
    y = p @ error
    route = (p - probs(k)) @ v
    middle = slice(1, -64)
    u, c, delta = _fit(p[:, :128, middle], y[:, :128], error[:, middle], vh[:, middle])
    change = p[:, :, middle] @ delta
    digits = torch.where(c < 0, 2., c).byte()
    data = torch.cat((signs.pack(u), mass._pack(digits).cpu()), 1)

    def sums(x):
        return torch.stack([a.sum(1) for a in x.split((128, 64, 64), 1)], 1)

    gain = sums(-((2 * y + change) * change).sum(-1))
    metrics = [sums(x.square().sum(-1)) for x in (y, y + change, route, y + route, y + route + change)]
    score = torch.minimum(.5 * gain[:, 0], gain[:, 1])
    counts = torch.stack(((c > 0).sum(1), (c < 0).sum(1)), 1)
    return data, score.cpu(), counts.cpu(), torch.stack(metrics, 1).cpu()


def repair(kv, decoded, queries, packet, limit, stats):
    buf = io.BytesIO()
    torch.save(packet, buf)
    stats.update(inner_sha256=hashlib.sha256(buf.getbuffer()).hexdigest(), inner_bytes=buf.tell(), ternary_heads=0)
    n = kv[0][0].size(2)
    per_head = 20 + (n - 65 + 4) // 5
    room = limit - buf.tell()
    if n <= 65 or room < per_head:
        return packet
    parts = [_layer(a, b, q) for a, b, q in zip(kv, decoded, queries, strict=True)]
    data, score, counts, metrics = (torch.cat(parts) for parts in zip(*parts, strict=True))
    if not torch.isfinite(metrics).all() or not torch.isfinite(score).all():
        raise ValueError("nonfinite ternary V metrics")
    order = score.argsort(descending=True, stable=True)
    ids = order[score[order] > 0][:room // per_head]
    while len(ids):
        trial = (*packet, (ids.short(), data[ids]))
        excess = response._size(trial) - limit
        if excess <= 0:
            before, after, route, full, updated = metrics.double().unbind(1)
            stats.update(ternary_heads=len(ids), positive=int(counts[ids, 0].sum()), negative=int(counts[ids, 1].sum()),
                         value_before=before.sum(0).tolist(), route=route.sum(0).tolist(), full_before=full.sum(0).tolist())
            before[ids] = after[ids]
            full[ids] = updated[ids]
            stats.update(value_after=before.sum(0).tolist(), full_after=full.sum(0).tolist())
            return trial
        ids = ids[:-((excess + per_head - 1) // per_head)]
    return packet


def check():
    k = torch.zeros(1, 8, 194, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    q = k.new_zeros(1, 32, 64, 128)
    target = v.clone()
    target[0, 3, 1:33] = .5
    target[0, 3, 33:65] = -.5
    source, dst, packet = [(k, target)], [(k, v)], (None, None)
    k[0, 3, 1, 0] = 128
    k[0, 3, [1, 33], 1] = 128
    q[0, 12:16, :, 1] = 128
    assert repair(source, dst, [q], packet, 8192, {}) is packet
    q[0, 12:16, :, 1] = 0
    q[0, 12:16, :, 0] = 128
    assert repair(source, dst, [q], packet, 1, {}) is packet
    assert repair(dst, dst, [q], packet, 8192, {}) is packet
    stats = {}
    trial = repair(source, dst, [q], packet, 8192, stats)
    ids, data = trial[2]
    assert ids.tolist() == [3] and stats["positive"] == stats["negative"] == 32
    assert stats["value_after"] == stats["full_after"] == [0., 0., 0.]
    assert response._size(trial) <= 8192
    changed = apply([(k.clone(), v.clone())], trial[2])[0]
    assert torch.equal(changed[0], k) and torch.equal(changed[1], target)
    q[:, :, 32:48, 0] = 0
    q[:, :, 32:48, 1] = 128
    assert repair(source, dst, [q], packet, 8192, {}) is packet
    q[:, :, 32:48, 1] = 0
    q[:, :, 32:48, 0] = 128
    q[:, :, 48:] = 0
    same = repair(source, dst, [q], packet, 8192, {})
    torch.testing.assert_close(same[2], trial[2], rtol=0, atol=0)
    common = v.clone()
    common[0, 3, 1:-64] = .5
    future = k.clone()
    future[0, 3, -1, 0] = 512
    result = repair([(future, common)], [(future, v)], [q], packet, 8192, {})
    assert torch.equal(apply([(future, v.clone())], result[2])[0][1], common)
    tiny = common * (2 ** -28)
    assert repair([(k, tiny)], dst, [q], packet, 8192, {}) is packet
    p = torch.ones(1, 1, 1, device="cuda")
    error = torch.full((1, 1, 128), .001, device="cuda")
    assert not _fit(p, error, error, torch.ones_like(error))[1].any()
    bad = [(ids.repeat(2), data.repeat(2, 1)), (ids + 5, data), (ids, data[:, :-1])]
    for col, val in ((18, 243), (-1, 81), (slice(0, 2), 0), (slice(0, 2), 255)):
        other = data.clone()
        other[:, col] = val
        bad.append((ids, other))
    for patch in bad:
        try:
            apply(dst, patch)
        except ValueError:
            continue
        raise AssertionError("accepted invalid ternary V packet")
