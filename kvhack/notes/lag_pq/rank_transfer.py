import math
import time

import torch

from notes.lag_pq import channel, disjoint_side, distill, omitted_side, response


def _halves(values):
    return values.unflatten(-1, (64, 2)).permute(0, 3, 1, 2)


def _update(src, dst, code):
    factors = code.float()
    u, v = (factors / factors.norm(dim=-1, keepdim=True)).unbind(1)
    projection = (src.contiguous().float() * u[:, None]).sum(-1, keepdim=True)
    return (dst.float() - channel.STEP * projection * v[:, None]).bfloat16()


def _rank(x, grad, stats):
    src = _halves(x).flatten(0, 1)
    dst = _halves(x).flip(1).flatten(0, 1)
    g = _halves(grad).flip(1).flatten(0, 1).float()
    cross = src.float().mT @ g
    if not cross.isfinite().all():
        raise ValueError("nonfinite transfer gradient")
    left, s, right = torch.linalg.svd(cross, full_matrices=False)
    factors = torch.stack((left[:, :, 0], right[:, 0]), 1)
    code = (127 * factors / factors.abs().amax(-1, keepdim=True)).round().to(torch.int8)
    new = _update(src, dst, code)
    gain = ((dst.float() - new.float()) * g).sum((1, 2))
    if not gain.isfinite().all():
        raise ValueError("nonfinite transfer gain")
    sigma = s[:, 0]
    valid = sigma > 0
    stats.update(map_positive=int((valid & (gain > 0)).sum()), map_negative=int((valid & (gain < 0)).sum()),
                 map_zero=int((valid & (gain == 0)).sum()))
    best, parity = gain.masked_fill(~valid, 0).view(-1, 2).max(1)
    heads = best.argsort(descending=True, stable=True)
    heads = heads[best[heads] > 0]
    ids = 2 * heads + parity[heads]
    counts = (new[ids] != dst[ids]).sum((1, 2))
    return ids.short().cpu(), code[ids].cpu(), gain[ids], channel.STEP * sigma[ids], counts


def _unpack(groups, patch, m, heads):
    if (not isinstance(patch, tuple) or len(patch) != 4 or
            any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" or not t.is_contiguous() for t in patch)):
        raise ValueError("invalid transfer packet")
    mask, data, ids, code = patch
    if (mask.dtype != torch.uint8 or ids.dtype != torch.int16 or ids.ndim != 1 or not 0 < len(ids) <= heads
            or (ids < 0).any() or (ids >= 2 * heads).any() or len((ids // 2).unique()) != len(ids)
            or code.dtype != torch.int8 or code.shape != (len(ids), 2, 64)
            or (code == -128).any() or (code.abs().amax(-1) != 127).any()):
        raise ValueError("invalid transfer factors")
    rows = disjoint_side.unpack(mask, groups, m)
    if (not len(rows) or (rows[1:] // 4 == rows[:-1] // 4).any()
            or data.dtype != torch.uint8 or data.shape != (len(rows), 14)):
        raise ValueError("invalid transfer rows")
    return rows, data


def _write(cache, ids, code):
    values = torch.cat([v[0] for _, v in cache])
    halves = _halves(values[:, 1:-64])
    index = ids.long().cuda()
    h, a = index // 2, index % 2
    dst = halves[h, 1 - a]
    new = _update(halves[h, a], dst, code.cuda())
    if not new.isfinite().all():
        raise ValueError("nonfinite transfer")
    halves[h, 1 - a] = new
    return [(k, v) for (k, _), v in zip(cache, values.view(len(cache), 1, 8, -1, 128), strict=True)]


def apply(frozen, basis, cache, mask, patch):
    original = _unpack(omitted_side._groups(basis), patch, cache[0][1].size(2) - 65, 8 * len(cache))
    omitted_side.apply(frozen, basis, cache, mask, original)
    return _write(cache, *patch[2:])


def _allocate(first, bitmap, data, ids, codes, limit):
    lo, hi = 0, len(ids)
    result = first
    while lo < hi:
        mid = (lo + hi + 1) // 2
        trial = (*first[:2], (bitmap, data, ids[:mid].clone(), codes[:mid].clone()))
        if response._size(trial) <= limit:
            result, lo = trial, mid
        else:
            hi = mid - 1
    return result, lo


@torch.enable_grad()
def _gradient(model, cache, ids, teacher):
    from notes.lag_pq.recall import _loss, _read

    logp, values = distill._log_probs(model, cache, ids, grad=True)
    loss = _loss(teacher, _read(logp, ids))
    before = float(loss.detach())
    if not math.isfinite(before):
        raise ValueError("nonfinite transfer loss")
    if not before:
        return before, None
    grads = torch.autograd.grad(loss, values)
    return before, torch.cat([g[0, :, 1:] for g in grads])


def extend(codec, model, current, first, fit, held, mean_loss, limit):
    from notes.lag_pq.recall import _stable

    start = time.monotonic()
    stats = codec.last_stats
    stats.update(calibration_accepted=stats["accepted"], accepted=False, map_trial=0, map_changed=0,
                 map_wire=stats["first_wire"], map_sha256=stats["first_sha256"])
    if len(first) == 2:
        return first
    omitted_side.apply(codec.frozen_ops, codec.side, current, first[0][1][0], first[2])
    before, grad = _stable(_gradient, model, current, *fit[0])
    stats["map_fit_before"] = before
    if grad is None:
        return first
    x = torch.cat([v[0, :, 1:-64] for _, v in current])
    ids, codes, gain, linear, counts = _rank(x, grad, stats)
    stats["map_eligible"] = len(ids)
    rows, data = first[2]
    selected = torch.zeros(x.size(1), 4, dtype=torch.bool)
    selected.view(-1)[rows.long()] = True
    order = rows.argsort()
    trial, count = _allocate(first, disjoint_side._pack(selected), data[order], ids, codes, limit)
    if not count:
        return first
    patch = trial[2]
    plain = _unpack(omitted_side._groups(codec.side), patch, x.size(1), len(x))
    if not torch.equal(plain[0], rows[order]) or not torch.equal(plain[1], data[order]):
        raise ValueError("changed omitted-group payload")
    updated = _write(current, *patch[2:])
    delta = x.float() - torch.cat([v[0, :, 1:-64] for _, v in updated]).float()
    measured = float((delta * grad.float()).sum())
    changed = int(delta.count_nonzero())
    torch.testing.assert_close(measured, float(gain[:count].sum()), rtol=1e-4, atol=1e-8)
    assert measured > 0 and changed == int(counts[:count].sum())
    after = mean_loss(updated, fit)
    stats.update(map_trial=count, map_changed=changed, map_gain=measured, map_bound=float(linear[:count].sum()),
                 map_fit_after=after)
    result = first
    if not math.isfinite(after):
        raise ValueError("nonfinite trial loss")
    if after < before:
        old, new = mean_loss(current, held), mean_loss(updated, held)
        if not math.isfinite(old) or not math.isfinite(new):
            raise ValueError("nonfinite held loss")
        stats.update(map_held_before=old, map_held_after=new)
        if new < old:
            size, digest = disjoint_side._fingerprint(trial)
            stats.update(accepted=True, map_wire=size, map_sha256=digest)
            result = trial
    stats["map_seconds"] = time.monotonic() - start
    return result


def verify(decoder, first, trial, restored, stats):
    baseline = decoder.decompress(first)
    if stats["accepted"]:
        patch = trial[2]
        rows, data = _unpack(omitted_side._groups(decoder.side), patch, first[0][0][0] - 65, len(baseline) * 8)
        order = first[2][0].argsort()
        assert torch.equal(rows, first[2][0][order]) and torch.equal(data, first[2][1][order])
        plain = decoder.decompress((*trial[:2], (rows, data)))
        assert all(torch.equal(a, b) for x, y in zip(baseline, plain, strict=True) for a, b in zip(x, y, strict=True))
        ids = patch[2].long()
        assert len(ids) == stats["map_trial"]
    else:
        assert disjoint_side._fingerprint(first) == disjoint_side._fingerprint(trial)
        ids = torch.empty(0, dtype=torch.long)
    assert all(torch.equal(k, j) for (k, _), (j, _) in zip(baseline, restored, strict=True))
    changed = torch.cat([v[0] != w[0] for (_, v), (_, w) in zip(baseline, restored, strict=True)])
    actual = _halves(changed).flatten(0, 1).flatten(1).any(1).nonzero().flatten().cpu()
    assert torch.equal(actual, (ids ^ 1).sort().values)
    assert int(changed.sum()) == (stats["map_changed"] if len(ids) else 0)
    return baseline


def check():
    x = torch.zeros(8, 128, 128, dtype=torch.bfloat16, device="cuda")
    x[:, :, 0] = 1
    assert not len(_rank(x, x, {})[0]) and not len(_rank(x, x * 0, {})[0])
    g = torch.zeros_like(x)
    g[:2, :, 1] = 1
    g[2, :2, 1] = g.new_tensor([1, -.9])
    x[2:4, 0, 1] = 64
    g[3, 0, 1] = 1
    g[4, :, :2] = x[4, :, :2] = 1
    g[5, :, 0], x[5, :, 1] = 1, 1
    stats = {}
    ids, code, gain, _, counts = _rank(x, g, stats)
    assert ids.tolist() == [0, 2, 8, 11] and (gain > 0).all() and (counts == 128).all()
    assert stats["map_negative"] == stats["map_zero"] == 1
    v = torch.zeros(1, 8, 193, 128, device="cuda", dtype=x.dtype)
    v[0, :, 1:-64] = x
    (_, new), = _write([(v, v)], ids, code)
    assert torch.equal(v[0, :, 1:-64], x) and (new[0, 0, 1:-64, 1] == -channel.STEP).all()
    assert (new[0, 5, 1:-64, 0] == 1 - channel.STEP).all()
    mask = torch.tensor([1, 0], dtype=torch.uint8)
    data = torch.zeros(1, 14, dtype=torch.uint8)
    first = (None, None, (torch.tensor([0], dtype=torch.int32), data))
    trial, count = _allocate(first, mask, data, ids, code, 8192)
    assert count == 4 and _allocate(first, mask, data, ids, code, 1) == (first, 0)
    groups = [[], [], [], []]
    assert _unpack(groups, trial[2], 3, 8)[0].tolist() == [0]
    corrupt = code.clone()
    corrupt[0, 0, 0] = -128
    for patch in ((mask, data, ids, corrupt), (mask, data, ids, code * 0), (mask, data, ids * 0, code),
                  (mask, data, ids + 16, code), (mask, data, ids, code[:, :1]), (mask, data, ids),
                  (mask * 3, data.repeat(2, 1), ids, code), (mask.flip(0) * 16, data, ids, code)):
        try:
            _unpack(groups, patch, 3, 8)
        except ValueError:
            continue
        raise AssertionError("accepted malformed transfer")
    g[0, 0, 1] = torch.nan
    try:
        _rank(x, g, {})
    except ValueError:
        return
    raise AssertionError("accepted nonfinite transfer gradient")
