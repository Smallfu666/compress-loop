import torch

from notes.lag_pq import response, signs, support, value_key


EMPTY_STATS = dict(depth_heads=0, fit_eligible=0, fit_before=0, fit_after=0, fit_lost=0,
                   held=0, hits_before=0, hits_after=0, error_before=0., error_after=0.)


def _inputs(cache, layer):
    return torch.cat([value_key._center(cache[i][1]) for i in (layer - 2, layer - 1)], -1)


def _restore(frozen, rot, k, x, factors):
    a = factors[:, :2].flatten(1)
    delta = (x * a[:, None]).sum(-1, keepdim=True) * factors[:, 2:]
    return (k.float() + frozen.rope(delta, *rot)).bfloat16()


def apply(frozen, cache, patch):
    n = cache[0][0].size(2)
    heads = 8 * len(cache)
    if (n <= signs.DISTANT_TAIL + 1 or not isinstance(patch, tuple) or len(patch) != 3
            or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" for t in patch)
            or any(t.shape != (1, 8, n, 128) or not t.is_cuda or t.dtype != torch.bfloat16
                   for pair in cache for t in pair)):
        raise ValueError("invalid depth-key packet")
    ids, code, scales = patch
    if (ids.ndim != 1 or ids.dtype != torch.int16 or not 0 < len(ids) <= heads - 16
            or len(ids.unique()) != len(ids) or (ids < 16).any() or (ids >= heads).any()
            or code.dtype != torch.uint8 or code.shape != (len(ids), 3, 64)
            or ((code & 15) == 15).any() or (code >> 4 == 15).any()
            or (code[:, :2] == 0x77).flatten(1).all(-1).any() or (code[:, 2] == 0x77).all(-1).any()
            or scales.dtype != torch.float16 or scales.shape != (len(ids), 3)
            or not (scales > 0).all() or not torch.isfinite(scales).all()):
        raise ValueError("invalid depth-key factors")
    dense = torch.zeros(heads, 3, 128, device="cuda")
    dense[ids.long().cuda()] = value_key._unpack(frozen, code, scales)
    rot = value_key._rotation(frozen, cache)
    for layer in (ids.long() // 8).unique().tolist():
        middle = cache[layer][0][0, :, 1:-64]
        factors = dense[8 * layer:8 * (layer + 1)]
        middle.copy_(_restore(frozen, rot, middle, _inputs(cache, layer), factors))
    return cache


def _hits(source, current, trial, q, start):
    logits = support._logits(source, q, start)
    top, winner = logits.max(-1)
    unique = top > logits.scatter_(-1, winner[..., None], -torch.inf).amax(-1)
    eligible = unique & (winner > 0) & (winner < source.size(2) - signs.DISTANT_TAIL)
    old, new = [eligible & (support._logits(k, q, start).argmax(-1) == winner) for k in (current, trial)]
    return eligible.sum(1), old.sum(1), new.sum(1), (old & ~new).sum(1)


def _propose(frozen, rot, source, decoded, layer, query):
    k = decoded[layer][0]
    cur = k[0, :, 1:-64]
    truth = source[0, :, 1:-64].float()
    x = _inputs(decoded, layer)
    residual = truth - cur.float()
    code, scales = value_key._fit(x, frozen.rope(residual, *rot, inverse=True))
    trial = k.clone()
    new = trial[0, :, 1:-64]
    new.copy_(_restore(frozen, rot, cur, x, value_key._unpack(frozen, code, scales)))
    before = residual.square().sum((1, 2))
    after = (truth - new.float()).square().sum((1, 2))
    fit = _hits(source, k, trial, query[:, :, -64:-16], 64)
    held = _hits(source, k, trial, query[:, :, -16:], 16)
    return code, scales, torch.stack((before, after, *fit, *held[:3]), 1).cpu()


def repair(frozen, kv, decoded, queries, packet, limit, stats):
    stats.update(EMPTY_STATS)
    if len(decoded) < 3 or decoded[0][0].size(2) <= signs.DISTANT_TAIL + 1:
        return packet
    rot = value_key._rotation(frozen, decoded)
    layers = [_propose(frozen, rot, k, decoded, i, q)
              for i, ((k, _), _, q) in enumerate(zip(kv, decoded, queries, strict=True)) if i >= 2]
    code, scales, metrics = (torch.cat(parts) for parts in zip(*layers, strict=True))
    if not torch.isfinite(metrics).all() or not torch.isfinite(scales).all():
        raise ValueError("nonfinite depth-key proposal")
    before, after, eligible, old, new, lost, held, hits, updated = metrics.double().unbind(1)
    recovered = (new - old).masked_fill((lost > 0) | (after >= before), 0)
    result = value_key._allocate(packet, code, scales, recovered, limit, offset=16)
    ids = result[2][0].long() - 16 if result is not packet else []
    stats.update(depth_heads=len(ids), fit_eligible=int(eligible.sum()), fit_before=int(old.sum()),
                 fit_after=int(old.sum() + recovered[ids].sum()), fit_lost=int(lost[ids].sum()),
                 held=int(held.sum()), hits_before=int(hits.sum()), hits_after=int(hits.sum() + (updated - hits)[ids].sum()),
                 error_before=float(before.sum()), error_after=float(before.sum() + (after - before)[ids].sum()))
    return result


def check(frozen):
    k = torch.zeros(1, 8, 321, 128, device="cuda", dtype=torch.bfloat16)
    v, w = torch.full_like(k, 3), torch.full_like(k, 5)
    v[0, 2, 1:3, 0] = k.new_tensor([4, 2])
    w[0, 2, 3:5, 1] = k.new_tensor([6, 4])
    angle = torch.arange(1, 5, device="cuda").float()
    amplitude = k.new_tensor([2, -2, 1, -1]).float()
    k[0, 2, -1, 0] = 10
    truth = k.clone()
    truth[0, 2, 1:5, 0] = amplitude * angle.cos()
    truth[0, 2, 1:5, 64] = amplitude * angle.sin()
    q = k.new_zeros(1, 32, 64, 128)
    q[0, 8] = truth[0, 2, 1]
    lost = _hits(truth, truth, k, q[:, :, :-16], 64)[3]
    assert lost.tolist() == [0, 0, 48, 0, 0, 0, 0, 0]
    packet, stats = (None, None), {}
    src = [(k, k), (k, k), (truth, k)]
    dst = [(k.clone(), v), (k.clone(), w), (k.clone(), k)]
    saved = [(a.clone(), b.clone()) for a, b in dst]
    result = repair(frozen, src, dst, [q] * 3, packet, 8192, stats)
    ids, code, scales = result[2]
    assert ids.tolist() == [18] and stats["error_after"] < stats["error_before"]
    assert stats["fit_eligible"] == stats["fit_after"] == 48 and stats["fit_before"] == stats["fit_lost"] == 0
    assert stats["held"] == stats["hits_after"] == 15 and not stats["hits_before"]
    assert repair(frozen, src, dst, [q] * 3, packet, response._size(result) - 1, stats) is packet
    assert not stats["depth_heads"] and stats["error_after"] == stats["error_before"]
    held_only = q.clone()
    held_only[:, :, :-16] = 0
    assert repair(frozen, src, dst, [held_only] * 3, packet, 8192, stats) is packet
    assert stats["held"] == 15 and not stats["fit_eligible"]
    apply(frozen, dst, result[2])
    for i, ((new, value), (old, original)) in enumerate(zip(dst, saved, strict=True)):
        assert torch.equal(value, original)
        if i < 2:
            assert torch.equal(new, old)
        else:
            torch.testing.assert_close(new, truth, rtol=0, atol=.01)
            assert torch.equal(new[:, :, :1], old[:, :, :1]) and torch.equal(new[:, :, -64:], old[:, :, -64:])
    for bad in ((ids - 8, code, scales), (ids + 8, code, scales), (ids.int(), code, scales),
                (ids, code | 15, scales), (ids, code | 240, scales), (ids, code[:, :2], scales),
                (ids, torch.full_like(code, 0x77), scales), (ids, code, scales * 0), (ids, code, scales * torch.nan),
                (ids.repeat(2), code.repeat(2, 1, 1), scales.repeat(2, 1))):
        try:
            apply(frozen, dst, bad)
        except ValueError:
            continue
        raise AssertionError("accepted malformed depth-key patch")
