import torch

from notes.lag_pq import channel, response, signs


def _far(k):
    return k[0, :, 1:-signs.DISTANT_TAIL]


def _logits(k, q, start):
    n = k.size(2)
    pos = torch.arange(q.size(2), device=k.device).repeat(4) + n - start
    query = q[0].float().reshape(8, -1, 128) * (128 ** -.5)
    return (query @ k[0].float().mT).masked_fill_(torch.arange(n, device=k.device) > pos[:, None], -torch.inf)


def _fit(k, q):
    probes = q[:, :, -64:-16]
    p = _logits(k, probes, 64).softmax(-1)[:, :, 1:-signs.DISTANT_TAIL]
    first, second = p.topk(2, dim=-1).values.unbind(-1)
    index = (first - second).argmax(-1)
    u = probes[0].reshape(8, -1, 128)[torch.arange(8, device=k.device), index].float()
    code = channel.pack(u / u.abs().amax(-1, keepdim=True).clamp_min(1e-20) * (7 * channel.STEP))
    scores = (_far(k).float() * channel.offsets(code.cuda())[:, None]).sum(-1)
    # max selects the first index even on ties.
    a, i = scores.max(-1)
    b, j = scores.scatter(-1, i[:, None], -torch.inf).max(-1)
    return code, torch.stack((i, j), 1).int(), torch.stack((a, b), 1)


def _project(x, u, ids, targets):
    x = x.float()
    dot = (x * u[:, None]).sum(-1)
    goal = torch.minimum(dot, targets[:, 1:]).scatter_(1, ids, targets)
    scale = (goal - dot) / u.square().sum(-1, keepdim=True).clamp_min(1e-12)
    return (x + scale[..., None] * u[:, None]).bfloat16()


def _decode(patch, layers, width):
    if not isinstance(patch, tuple) or len(patch) != 3 or width < 2:
        raise ValueError("invalid support packet")
    for part, dtype, size in zip(patch, (torch.uint8, torch.int32, torch.float32), (64, 2, 2), strict=True):
        if (not isinstance(part, torch.Tensor) or part.device.type != "cpu" or part.dtype != dtype
                or part.shape != (layers, 8, size)):
            raise ValueError("invalid support tensor")
    code, ids, targets = patch
    if (((code & 15) == 15).any() or (code >> 4 == 15).any() or (ids < 0).any()
            or (ids >= width).any() or (ids[..., 0] == ids[..., 1]).any()
            or not torch.isfinite(targets).all() or (targets[..., 0] < targets[..., 1]).any()
            or ((code == 0x77).all(-1) & (targets != 0).any(-1)).any()):
        raise ValueError("invalid support constraint")
    return zip(channel.offsets(code.cuda()), ids.long().cuda(), targets.cuda(), strict=True)


def apply(cache, patch):
    n = cache[0][0].size(2)
    if any(t.shape != (1, 8, n, 128) or not t.is_cuda or t.dtype != torch.bfloat16
           for pair in cache for t in pair):
        raise ValueError("invalid decoded cache")
    for (k, _), args in zip(cache, _decode(patch, len(cache), _far(cache[0][0]).size(1)), strict=True):
        x = _far(k)
        x.copy_(_project(x, *args))
    return cache


def _measure(k, current, queries, u, ids, targets):
    q = queries[:, :, -16:]
    original = _logits(k, q, 16)
    top, winner = original.max(-1)
    margin = top - original.scatter_(-1, winner[..., None], -torch.inf).amax(-1)
    eligible = (winner > 0) & (winner <= _far(k).size(1)) & (margin > 0)
    covered = ((winner[..., None] - 1) == ids[:, None]).any(-1) & eligible
    values = [eligible.sum(), covered.sum(), (targets[:, 0] > targets[:, 1]).sum()]
    x = _far(current)
    for test in (current, current.clone()):
        if test is not current:
            _far(test).copy_(_project(x, u, ids, targets))
            values.append((_far(test) != x).any(-1).sum())
        score = (_far(test).float() * u[:, None]).sum(-1)
        values.append(((score.argmax(-1) == ids[:, 0]) & (targets[:, 0] > targets[:, 1])).sum())
        logits = _logits(test, q, 16)
        hit = logits.argmax(-1) == winner
        selected = logits.gather(-1, winner[..., None]).squeeze(-1)
        gap = selected - logits.scatter_(-1, winner[..., None], -torch.inf).amax(-1)
        values.extend(((hit & eligible).sum(), (margin - gap).clamp_min(0).masked_fill(~eligible, 0).sum()))
    return torch.stack(values)


def repair(kv, decoded, queries, packet, limit, stats):
    width = _far(kv[0][0]).size(1)
    if width < 2 or response._size(packet) + 80 * 8 * len(kv) > limit:
        return packet
    parts = [_fit(k, q) for (k, _), q in zip(kv, queries, strict=True)]
    patch = tuple(torch.stack(field).cpu() for field in zip(*parts, strict=True))
    result = (*packet, patch)
    if response._size(result) > limit:
        return packet
    constraints = _decode(patch, len(kv), width)
    metrics = [_measure(k, cur, q, *args) for (k, _), (cur, _), q, args in
               zip(kv, decoded, queries, constraints, strict=True)]
    keys = ("held", "covered", "unique_leaders", "rank_before", "hits_before", "loss_before",
            "changed", "rank_after", "hits_after", "loss_after")
    stats.update(zip(keys, torch.stack(metrics).double().sum(0).tolist(), strict=True))
    stats["support_heads"] = len(kv) * 8
    return result


def check():
    k = torch.zeros(1, 8, 323, 128, device="cuda", dtype=torch.bfloat16)
    q = k.new_zeros(1, 32, 64, 128)
    q[:, :4, :, 0] = 1
    k[0, 0, 1:4, 0] = k.new_tensor([4, 2, 2])
    bad = k.clone()
    bad[0, 0, 1:4, 0] = k.new_tensor([-1, 0, 9])
    bad[0, 1, 1, 0] = 3
    bad[0, 0, 3, 1] = 7
    src, dst = [(k, k)], [(bad, k)]
    base = (None, None)
    assert repair(src, dst, [q], base, 1, {}) is base
    stats = {}
    result = repair(src, dst, [q], base, 8192, stats)
    assert repair(src, dst, [q], base, response._size(result) - 1, {}) is base
    code, ids, scores = result[2]
    assert ids[0, 0].tolist() == [0, 1] and stats["changed"] == 3
    assert stats["held"] == stats["covered"] == stats["hits_after"] == 64 and not stats["hits_before"]
    expected = bad.clone()
    expected[0, 0, 1:4, 0] = k[0, 0, 1:4, 0]
    new, v = apply(dst, result[2])[0]
    assert torch.equal(new, expected) and v is k
    for invalid in ((code | 15, ids, scores), (code[:, :7], ids, scores), (code, ids * 0, scores),
                    (code, ids + 3, scores), (code, ids, scores.flip(-1)), (code, ids, scores * torch.nan),
                    (torch.full_like(code, 0x77), ids, scores)):
        try:
            apply(dst, invalid)
        except ValueError:
            continue
        raise AssertionError("accepted malformed support packet")
