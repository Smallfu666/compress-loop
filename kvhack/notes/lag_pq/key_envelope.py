"""Minimize the largest fixed-query error envelope after omitted-side reconstruction."""

from itertools import combinations
import math
import time

import torch

from notes.lag_pq import disjoint_side, omitted_side, response


def _weights(gamma):
    return gamma.double().square().unflatten(-1, (2, 64)).amax(-2).repeat(1, 2)


def _scales(model):
    core = model.model
    rope = core.rotary_emb
    heads = [layer.self_attn for layer in core.layers]
    if (len(heads) != 36 or rope.inv_freq.shape != (64,) or rope.attention_scaling != 1
            or any(a.head_dim != 128 or a.scaling != 128 ** -.5
                   or type(a.q_norm).__name__ != "Qwen3RMSNorm" or a.q_norm.variance_epsilon <= 0
                   or a.q_norm.weight.shape != (128,) for a in heads)):
        raise ValueError("unsupported query normalization or rotary geometry")
    gamma = torch.stack([a.q_norm.weight.detach() for a in heads])
    if not gamma.isfinite().all():
        raise ValueError("nonfinite query scale")
    return _weights(gamma)


def _bounds(original, cache, weights):
    rows = []
    for (truth, _), (keys, _), w in zip(original, cache, weights, strict=True):
        e = truth[0, :, 1:-64].double() - keys[0, :, 1:-64].double()
        rows.append((e.square_() * w).sum(-1))
    bounds = torch.stack(rows).flatten()
    if not bounds.isfinite().all():
        raise ValueError("nonfinite key bound")
    return bounds


def _choose(terms, budget, omitted):
    # Each pre-action residual above T costs one mandatory overwrite to achieve T.
    values, columns = terms.sort(dim=1, descending=True, stable=True)
    priorities = values.flip(1).cumsum(1).flip(1).flatten()
    order = priorities.argsort(descending=True, stable=True)
    selected = order[:budget]
    selected = selected[priorities[selected] > 0]
    next_bound = float(priorities[order[budget]]) if budget < len(order) else 0.
    rows = selected // terms.size(1)
    return rows, columns.flatten()[selected], max(next_bound, omitted)


def _select(original, current, weights, budget, stats):
    bounds = _bounds(original, current, weights)
    ranked, order = bounds.sort(descending=True, stable=True)
    shortlist = order[:budget]
    omitted = float(ranked[budget]) if budget < len(order) else 0.
    m = original[0][0].size(2) - 65
    h, t = shortlist // m, 1 + shortlist % m
    truth = torch.cat([k[0] for k, _ in original])[h, t]
    old = torch.cat([k[0] for k, _ in current])[h, t]
    terms = (truth.double() - old.double()).square() * weights[h // 8]
    torch.testing.assert_close(terms.sum(1), ranked[:budget], rtol=1e-12, atol=0.)
    rows, cols, target = _choose(terms, budget, omitted)
    ids = (128 * shortlist[rows] + cols).int().cpu()
    values = truth[rows, cols].cpu()
    if len(ids):
        counts = rows.bincount(minlength=len(shortlist))
        per_head = h[rows].bincount(minlength=len(current) * 8)
        stats.update(key_rows=int((counts > 0).sum()), key_dense=int((counts >= 44).sum()),
                     key_peak_row=int(counts.max()), key_heads=int((per_head > 0).sum()),
                     key_peak_head=int(per_head.max()), key_before=float(ranked[0]), key_target=target,
                     key_omitted=omitted, key_p99_before=float(ranked[len(ranked) // 100]))
    return ids, values


def _capacity(first, bitmap, data, limit):
    def size(count):
        ids = torch.zeros(count, dtype=torch.int32)
        values = torch.zeros(count, dtype=torch.bfloat16)
        return response._size((*first[:2], (bitmap, data, ids, values)))

    lo, hi = 0, limit // 6 + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if size(mid) <= limit:
            lo = mid
        else:
            hi = mid
    assert size(lo + 1) > limit
    return lo


def _unpack(groups, patch, m, heads):
    if (not isinstance(patch, tuple) or len(patch) != 4 or not 128 <= m <= 32768 - 65
            or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.layout != torch.strided
                   or not t.is_contiguous() or t.storage_offset()
                   or t.untyped_storage().nbytes() != t.numel() * t.element_size() for t in patch)):
        raise ValueError("invalid key envelope packet")
    bitmap, data, ids, values = patch
    if (bitmap.dtype != torch.uint8 or ids.dtype != torch.int32 or ids.ndim != 1
            or not 0 < len(ids) <= heads * m * 128 or (ids < 0).any() or (ids >= heads * m * 128).any()
            or len(ids.unique()) != len(ids) or values.dtype != torch.bfloat16
            or values.shape != ids.shape or not values.isfinite().all()):
        raise ValueError("invalid key indices or values")
    rows = disjoint_side.unpack(bitmap, groups, m)
    if (not len(rows) or (rows[1:] // 4 == rows[:-1] // 4).any()
            or data.dtype != torch.uint8 or data.shape != (len(rows), 14)):
        raise ValueError("invalid key envelope side data")
    return rows, data


def _write(cache, ids, values):
    keys = torch.cat([k[0] for k, _ in cache])
    m = keys.size(1) - 65
    index = ids.long().cuda()
    h, t, c = index // (128 * m), 1 + index // 128 % m, index % 128
    values = values.cuda()
    if keys.dtype != torch.bfloat16 or (keys[h, t, c] == values).any():
        raise ValueError("invalid or unchanged key overwrite")
    keys[h, t, c] = values
    return [(k, v) for k, (_, v) in zip(keys.view(len(cache), 1, 8, -1, 128), cache, strict=True)]


def apply(frozen, basis, cache, mask, patch):
    plain = _unpack(omitted_side._groups(basis), patch, cache[0][0].size(2) - 65, 8 * len(cache))
    omitted_side.apply(frozen, basis, cache, mask, plain)
    return _write(cache, *patch[2:])


def _same(a, b):
    assert torch.stack([(x.view(torch.int16) == y.view(torch.int16)).all()
                        for p, q in zip(a, b, strict=True) for x, y in zip(p, q, strict=True)]).all()


def fallback(stats, first):
    size, digest = disjoint_side._fingerprint(first)
    if "first_sha256" in stats:
        assert (size, digest) == (stats["first_wire"], stats["first_sha256"])
    stats.update(calibration_accepted=stats["accepted"], accepted=False, first_wire=size, first_sha256=digest,
                 key_count=0, key_wire=size, key_sha256=digest)
    return first


def extend(codec, model, original, current, first, limit):
    start = time.monotonic()
    stats = codec.last_stats
    fallback(stats, first)
    if len(first) == 2:
        return first
    m = current[0][0].size(2) - 65
    rows, data = first[2]
    selected = torch.zeros(m, 4, dtype=torch.bool)
    selected.view(-1)[rows.long()] = True
    bitmap = disjoint_side._pack(selected)
    order = rows.argsort()
    packed = data[order]
    plain = disjoint_side.unpack(bitmap, omitted_side._groups(codec.side), m), packed
    assert torch.equal(plain[0], rows[order]) and torch.equal(plain[1], data[order])
    copy = [(k.clone(), v.clone()) for k, v in current]
    for cache, patch in ((current, first[2]), (copy, plain)):
        omitted_side.apply(codec.frozen_ops, codec.side, cache, first[0][1][0], patch)
    _same(current, copy)
    del copy
    budget = _capacity(first, bitmap, packed, limit)
    stats["key_budget"] = budget
    if not budget:
        return first
    weights = _scales(model)
    ids, values = _select(original, current, weights, budget, stats)
    if not len(ids):
        return first
    patch = bitmap, packed, ids, values
    _unpack(omitted_side._groups(codec.side), patch, m, 8 * len(current))
    result = (*first[:2], patch)
    size, digest = disjoint_side._fingerprint(result)
    assert size <= limit
    repaired = _write(current, ids, values)
    after = _bounds(original, repaired, weights).sort(descending=True).values
    assert math.isclose(float(after[0]), stats["key_target"], rel_tol=1e-12, abs_tol=0.)
    assert float(after[0]) <= stats["key_before"] and float(after[0]) >= stats["key_omitted"]
    changed = (ids.long() // 128).unique().cuda()
    h, t = changed // m, 1 + changed % m
    norms = [torch.cat([k[0] for k, _ in cache])[h, t].double().norm(dim=-1) for cache in (current, repaired)]
    stats.update(accepted=True, key_count=len(ids), key_wire=size, key_sha256=digest,
                 key_after=float(after[0]), key_p99_after=float(after[len(after) // 100]),
                 key_norm_change=float((norms[0] - norms[1]).abs().sum()), key_seconds=time.monotonic() - start)
    return result


def verify(decoder, first, trial, restored, truth, stats):
    baseline = decoder.decompress(first)
    if not stats["accepted"]:
        assert disjoint_side._fingerprint(first) == disjoint_side._fingerprint(trial)
        _same(baseline, restored)
        return baseline
    m = baseline[0][0].size(2) - 65
    plain = _unpack(omitted_side._groups(decoder.side), trial[2], m, 8 * len(baseline))
    order = first[2][0].argsort()
    assert all(torch.equal(x, y[order]) for x, y in zip(plain, first[2], strict=True))
    _same(baseline, decoder.decompress((*trial[:2], plain)))
    ids, values = trial[2][2:]
    assert len(ids) == stats["key_count"]
    changed = []
    for (old, v), (new, w), (src, _) in zip(baseline, restored, truth, strict=True):
        assert torch.equal(v.view(torch.int16), w.view(torch.int16))
        diff = new.view(torch.int16) != old.view(torch.int16)
        assert not diff[:, :, 0].any() and not diff[:, :, -64:].any()
        assert torch.equal(new[diff].view(torch.int16), src[diff].view(torch.int16))
        changed.append(diff[0, :, 1:-64])
    assert torch.equal(torch.cat(changed).flatten().nonzero().flatten().cpu(), ids.long().sort().values)
    actual = torch.cat([k[0, :, 1:-64] for k, _ in restored]).flatten()[ids.long().cuda()]
    assert torch.equal(actual.cpu().view(torch.int16), values.view(torch.int16))
    return baseline


def check():
    for example in ([[10, 0], [9, 0]], [[5, 5, 5], [5, 5, 5]], [[50, 12, 8], [1, 0, 0]],
                    [[0, 0], [0, 0]], [[1.e-40, 0], [0, 2.e-40]]):
        x = torch.tensor(example, dtype=torch.double, device="cuda")
        for b in range(x.numel() + 1):
            best = min(max(sum(term for c, term in enumerate(row) if i * len(row) + c not in skip)
                           for i, row in enumerate(example)) for skip in combinations(range(x.numel()), b))
            ranked, order = x.sum(1).sort(descending=True, stable=True)
            miss = float(ranked[b]) if b < len(x) else 0.
            rows, cols, bound = _choose(x[order[:b]], b, miss)
            y = x.clone()
            y[order[rows], cols] = 0
            assert math.isclose(bound, best, rel_tol=1e-12) and math.isclose(float(y.sum(1).max()), best, rel_tol=1e-12)
            assert len(rows) == min(b, int(x.count_nonzero()))
            if b == 1 and example[0][0] == 5:
                assert (int(rows[0]), int(cols[0])) == (0, 0)
    gamma = torch.zeros(1, 128, dtype=torch.double, device="cuda")
    gamma[0, 64] = -7
    e = torch.zeros_like(gamma)
    e[0, 0] = 2
    direction = gamma * torch.cat((e[:, 64:], -e[:, :64]), 1)
    q = gamma * direction / direction.norm()
    rotated = torch.cat((-q[:, 64:], q[:, :64]), 1)
    assert float((rotated * e).sum().square()) == float((_weights(gamma) * e.square()).sum()) == 196
    assert not _weights(gamma * 0).any()
    bitmap = torch.zeros(65, dtype=torch.uint8)
    bitmap[0] = 1
    data = torch.zeros(1, 14, dtype=torch.uint8)
    first = (None, None, (torch.tensor([0], dtype=torch.int32), data))
    ids = torch.tensor([0, 8 * 129 * 128 - 1], dtype=torch.int32)
    values = torch.tensor([1., -1.], dtype=torch.bfloat16)
    patch = bitmap, data, ids, values
    assert _capacity(first, bitmap, data, 1) == 0
    limit = response._size((None, None, patch))
    assert _capacity(first, bitmap, data, limit) >= 2
    assert _unpack([[]] * 4, patch, 129, 8)[0].tolist() == [0]
    z = torch.zeros(1, 8, 194, 128, dtype=torch.bfloat16, device="cuda")
    ((k, v),) = _write([(z, z)], ids, values)
    assert k[0, 0, 1, 0] == 1 and k[0, -1, -65, -1] == -1 and not v.any() and k.count_nonzero() == 2
    for bad in ((bitmap, data, ids * 0, values), (bitmap, data, ids - 1, values),
                (bitmap, data, ids + 1, values), (bitmap, data, ids.long(), values),
                (bitmap, data, ids, values.float()), (bitmap, data, ids, values * torch.nan),
                (bitmap, data, ids, values[:1]), (bitmap * 3, data.repeat(2, 1), ids, values),
                (bitmap.flip(0) * 16, data, ids, values), (bitmap, data, ids)):
        try:
            _unpack([[]] * 4, bad, 129, 8)
        except ValueError:
            continue
        raise AssertionError("accepted malformed key envelope")
    try:
        _write([(k, v)], ids, values)
    except ValueError:
        return
    raise AssertionError("accepted unchanged keys")
