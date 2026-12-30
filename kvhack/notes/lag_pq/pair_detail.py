import hashlib
import io

import torch

from notes.lag_pq import joint_selection, omitted_side


def _pairs(order, sizes):
    # Group sizes preserve exact identities even when prediction labels collide.
    rows = order.tolist()
    end = len(rows) + 1 - 64
    out, start = [], 0
    for size in sizes.tolist():
        stop = start + size
        for i in range(start, stop - 1, 2):
            a, b = rows[i] + 1, rows[i + 1] + 1
            if 0 < a < end and 0 < b < end:
                out.append((a, b))
        start = stop
    return torch.tensor(out, dtype=torch.long).reshape(-1, 2)


def _axis(frozen, old, phase):
    x, y = frozen.rope(old, *phase, inverse=True).unbind(-2)
    detail = (x - y) * .5
    return frozen.rope(torch.stack((detail, -detail), -2), *phase)


def _project(old, error, u):
    norm = u.square().sum((-2, -1))
    dot = (error * u).sum((-2, -1))
    a = (dot / norm.masked_fill(norm == 0, 1)).clamp(-.5, 1).half()
    new = (old + a.float()[..., None, None] * u).bfloat16()
    delta = new.float() - old
    gain = (delta.double() * (2 * error.double() - delta.double())).sum((-2, -1))
    valid = (gain > 0) & (a != 0) & (delta != 0).any(-1).all(-1)
    return a, new, gain, valid


def _scores(teacher, student, shift, pairs, positions):
    # [head, stream * query, position]. Both distributions include every visible key.
    visible = torch.arange(student.size(-1), device=student.device) <= positions[:, None]
    rows = pairs.flatten()
    p, r = (x.masked_fill(~visible, -torch.inf).softmax(-1).index_select(-1, rows)
            for x in (teacher, student))
    z = r * shift.expm1()
    bound = (p * shift - z).unflatten(-1, (-1, 2)).sum(-1)
    # Subtract finite logits. A one-sided observation contributes only to the full bound.
    i, j = student.index_select(-1, rows).unflatten(-1, (-1, 2)).unbind(-1)
    left, right = p.unflatten(-1, (-1, 2)).unbind(-1)
    a, b = shift.unflatten(-1, (-1, 2)).unbind(-1)
    l, h = i - j, a - b
    zero = torch.zeros_like(l)
    change = torch.logaddexp(zero, l + h) - torch.logaddexp(zero, l)
    conditional = left * h - (left + right) * change
    both = visible.index_select(-1, rows).unflatten(-1, (-1, 2)).all(-1)
    return bound, conditional.masked_fill(~both, 0), z.unflatten(-1, (-1, 2)).sum(-1)


def _layer(frozen, src, dst, q, pairs, phase, positions):
    old = dst[0, :, pairs].float()
    error = src[0, :, pairs].float() - old
    u = _axis(frozen, old, phase)
    a, new, gain, valid = _project(old, error, u)
    # Squared cosine of the pre-rotation contrast error and decoded contrast.
    x, y = frozen.rope(error, *phase, inverse=True).unbind(-2)
    direction = frozen.rope(old, *phase, inverse=True)
    d = direction[:, :, 0] - direction[:, :, 1]
    norm = d.square().sum(-1) * (x - y).square().sum(-1)
    alignment = ((x - y) * d).sum(-1).square() / norm.masked_fill(norm == 0, 1)
    probes = q[0].index_select(1, positions).reshape(8, -1, 128).double() * (128 ** -.5)
    shift = probes @ (new.float() - old).flatten(1, 2).double().mT
    b, c, z = _scores(probes @ src[0].double().mT, probes @ dst[0].double().mT,
                      shift, pairs, positions.repeat(4))
    b, c = (x.unflatten(1, (4, 96)).sum(1) for x in (b, c))
    fit_b, fit_c = b[:, :64].sum(1), c[:, :64].sum(1)
    eligible = valid & (fit_b > 0) & (fit_c > 0)
    metrics = torch.stack((fit_b, fit_c, b[:, 64:].sum(1), c[:, 64:].sum(1), gain,
                           alignment, norm > 0, valid, eligible, a), -1)
    return metrics, new, z.unflatten(1, (4, 96))


def _writes(frozen, cache, pairs, rot, code, expected=None):
    ids, coeff = code
    m = len(pairs)
    counts = torch.bincount(ids.long() // (8 * m), minlength=len(cache)).tolist()
    heads = (ids.long() // m % 8).to(pairs.device).split(counts)
    indices = (ids.long() % m).to(pairs.device).split(counts)
    scales = coeff.to(pairs.device).split(counts)
    checks = []
    for layer, ((key, _), h, p, a) in enumerate(zip(cache, heads, indices, scales, strict=True)):
        if not len(h):
            continue
        at = (0, h[:, None], pairs[p])
        old = key[at].float()
        phase = tuple(t[pairs[p]] for t in rot)
        new = (old + a.float()[:, None, None] * _axis(frozen, old, phase)).bfloat16()
        checks.append(new.isfinite().all() & (new != old).any(-1).all())
        if expected is None:
            key[at] = new
        else:
            checks.append((new == expected[layer][h, p]).all())
    if not torch.stack(checks).all():
        raise ValueError("invalid or ineffective pair write")


def apply(frozen, cache, body, code):
    if not isinstance(code, tuple) or len(code) != 2:
        raise ValueError("invalid pair detail payload")
    ids, a = code
    n = cache[0][0].size(2)
    pairs = _pairs(*body[0][3][1:3])
    if (n < 193 or not len(pairs) or
            any(not isinstance(x, torch.Tensor) or x.device.type != "cpu" or x.ndim != 1
                or x.dtype != dtype or not x.is_contiguous() or x.untyped_storage().nbytes() != x.nbytes
                for x, dtype in ((ids, torch.int32), (a, torch.float16)))
            or not 0 < len(ids) == len(a) or not (ids[1:] > ids[:-1]).all()
            or ids[0] < 0 or ids[-1] >= len(cache) * 8 * len(pairs)
            or not ((a >= -.5) & (a <= 1) & (a != 0)).all()):
        raise ValueError("invalid pair detail records")
    device = cache[0][0].device
    rot = tuple(t.squeeze(1) for t in frozen.rope_cos_sin(n, 128, device))
    _writes(frozen, cache, pairs.to(device), rot, code)
    return cache


def repair(frozen, kv, decoded, queries, packet, limit, stats):
    n, device = kv[0][0].size(2), kv[0][0].device
    if any(q.shape != (1, 32, n, 128) for q in queries):
        raise ValueError("expected full prefix queries")
    pairs = _pairs(*packet[0][0][3][1:3]).to(device)
    m = len(pairs)
    positions = joint_selection._positions(n, device)
    rot = tuple(t.squeeze(1) for t in frozen.rope_cos_sin(n, 128, device))
    phase = tuple(t[pairs] for t in rot)
    stats.update(pair_count=m, eligible=0, detail_pairs=0, expansions=0, contractions=0,
                 full_bound=0., full_gain=0., conditional_gain=0., full_held=0., conditional_held=0.,
                 physical_gain=0., alignment_sum=0., alignment_count=0, sent_alignment_sum=0.,
                 sent_alignment_count=0, sse_held=0., overlap=0, layer_counts=[0] * len(kv),
                 wire_sha256=stats["inner_sha256"], query_bytes=sum(q.nbytes for q in queries))
    if not m:
        stats.update(peak_allocated=torch.cuda.max_memory_allocated())
        return packet
    layers = [_layer(frozen, k, y, q, pairs, phase, positions)
              for (k, _), (y, _), q in zip(kv, decoded, queries, strict=True)]
    data, expected, z = zip(*layers, strict=True)
    metrics = torch.stack(data).flatten(0, 2)
    if not metrics.isfinite().all():
        raise ValueError("nonfinite pair metrics")
    b, c, held_b, held_c, gain, alignment, nonzero, valid, eligible, a = metrics.unbind(-1)
    score = c.masked_fill(~eligible.bool(), 0)
    room = max(0, limit - stats["inner_bytes"])
    ranked = score.argsort(descending=True, stable=True)[:room // 6]
    ranked = ranked[score[ranked] > 0]
    result = omitted_side._allocate(packet, ranked.int().cpu(), a[ranked].half().cpu(), limit)
    stats.update(eligible=int(eligible.sum()), alignment_sum=float(alignment.sum()),
                 alignment_count=int(nonzero.sum()), peak_allocated=torch.cuda.max_memory_allocated())
    if result is packet:
        return packet
    ids, scales = result[2]
    ids, order = ids.sort()
    scales = scales[order]
    code = ids, scales
    result = (*packet, code)
    _writes(frozen, decoded, pairs, rot, code, expected)
    buf = io.BytesIO()
    torch.save(result, buf)
    assert stats["inner_bytes"] + 6 * len(ids) <= buf.tell() <= limit
    paid = ids.long().to(device)
    mask = torch.zeros_like(score, dtype=torch.bool)
    mask[paid] = True
    selected = mask.view(len(kv), 8, m)
    # Shared normalizer per causal query, including all simultaneously paid edits.
    total = torch.stack([w.masked_fill(~keep[:, None, None], 0).sum(-1)
                         for w, keep in zip(z, selected, strict=True)])
    slack = (total - total.log1p()).sum((0, 1, 2))
    if not slack.isfinite().all():
        raise ValueError("invalid joint partition")
    simple = gain.masked_fill(~valid.bool(), 0).argsort(descending=True, stable=True)[:len(ids)]
    stats.update(detail_pairs=len(ids), expansions=int((scales > 0).sum()),
                 contractions=int((scales < 0).sum()), layer_counts=selected.sum((1, 2)).tolist(),
                 full_bound=float(b[paid].sum()), full_gain=float(b[paid].sum() + slack[:64].sum()),
                 conditional_gain=float(c[paid].sum()), full_held=float(held_b[paid].sum() + slack[64:].sum()),
                 conditional_held=float(held_c[paid].sum()), physical_gain=float(gain[paid].sum()),
                 sent_alignment_sum=float(alignment[paid].sum()), sent_alignment_count=int(nonzero[paid].sum()),
                 sse_held=float(held_c[simple].sum()), overlap=int(mask[simple].sum()),
                 wire_sha256=hashlib.sha256(buf.getbuffer()).hexdigest())
    return result


def verify(kv, before, restored, stats):
    changed, gains = [], []
    for (truth, _), (k, v), (new, value) in zip(kv, before, restored, strict=True):
        assert torch.equal(v, value) and torch.equal(k[:, :, -64:], new[:, :, -64:])
        changed.append((new != k).any(-1).sum())
        diff = new.double() - k.double()
        gains.append((diff * (2 * truth.double() - new.double() - k.double())).sum())
    assert torch.stack(changed).tolist() == [2 * count for count in stats["layer_counts"]]
    torch.testing.assert_close(float(torch.stack(gains).sum()), stats["physical_gain"], atol=1e-7, rtol=1e-8)


def check(frozen):
    order = torch.tensor([1, 0, 3, 2, 4, 128, 5, 6, *range(7, 128), *range(129, 192)])
    sizes = torch.tensor([3, 2, 3] + [1] * 184)
    pairs = _pairs(order, sizes)
    assert pairs.tolist() == [[2, 1], [3, 5]]
    assert not len(_pairs(order, torch.ones_like(order)))
    body = ((193, 1., None, (torch.zeros_like(order), order, sizes)), None)
    x = torch.ones(5, 2, 128, device="cuda")
    x[:, 1].neg_()
    x[-1].zero_()
    error = x * x.new_tensor([.25, -.25, 3., -2., 1.])[:, None, None]
    a, new, _, valid = _project(x, error, x)
    assert a.tolist() == [.25, -.25, 1., -.5, 0.] and valid.tolist() == [True] * 4 + [False]
    torch.testing.assert_close(new[0].float(), x[0] * 1.25)
    positions = torch.tensor([0, 1, 3, 5], device="cuda")
    pairs = pairs.cuda()
    old = torch.arange(24, device="cuda", dtype=torch.float64).view(1, 4, 6) / 8
    teacher = -old
    delta = old.new_tensor([-.1, .1, .2, -.3]).expand(1, 4, 4)
    b, c, z = _scores(teacher, old, delta, pairs, positions)
    after = old.clone()
    after[:, :, pairs.flatten()] += delta
    assert not c[:, :2].any() and not c[:, 2, 1].any() and b[0, 1, 0] != 0
    for i, t in enumerate(positions.tolist()):
        p = teacher[0, i, :t+1].softmax(0)
        left, right = (v[0, i, :t+1].log_softmax(0) for v in (old, after))
        direct = p @ (right - left)
        s = z[0, i].sum()
        torch.testing.assert_close(b[0, i].sum() + s - s.log1p(), direct)
        assert direct + 1e-12 >= b[0, i].sum()
        for j, pair in enumerate(pairs):
            if int(pair.max()) <= t:
                gain = p[pair] @ (right[pair].log_softmax(0) - left[pair].log_softmax(0))
                torch.testing.assert_close(c[0, i, j], gain)
    k = torch.zeros(1, 8, 193, 128, device="cuda", dtype=torch.bfloat16)
    k[0, 0, [2, 3]] = 1
    ids = torch.tensor([0, 1], dtype=torch.int32)
    scales = a[:2].cpu()
    fixed = apply(frozen, [(k.clone(), k)], body, (ids, scales))[0][0]
    assert (fixed != k).any(-1).sum() == 4
    for code in ((ids.long(), scales), (ids.flip(0), scales), (ids * 0, scales), (ids + 16, scales),
                 (ids + 2, scales), (ids, scales.float()), (ids, scales * 0), (ids, scales * 5),
                 (ids, scales * torch.nan), (ids, scales[:1]), (ids, torch.cat((scales, scales))[:2])):
        try:
            apply(frozen, [(k.clone(), k)], body, code)
        except ValueError:
            continue
        raise AssertionError("accepted invalid pair records")
