"""Model-free V corrections from two quantized prefix attention rows per KV head."""

import hashlib
import io

import torch

from notes.lag_pq import support, value_key


def _quantize(x):
    step = (x.abs().amax(-1) / 7).half()
    valid = step.isfinite() & (step > 0)
    units = (x / step.masked_fill(~valid, 1).float()[..., None]).round().clamp(-7, 7)
    valid &= units.abs().amax(-1) == 7
    q = (units + 7).byte()
    return q[..., ::2] | (q[..., 1::2] << 4), step, valid.all(1)


def _decode(code, step):
    units = torch.stack((code & 15, code >> 4), -1).flatten(-2).float() - 7
    return units * step.float()[..., None]


def _columns(logits):
    x = logits - logits.mean(-1, keepdim=True)
    norm = x.norm(dim=-1, keepdim=True)
    f = x / norm.clamp_min(1e-10)
    valid = (norm > 1e-10).all((1, 2)) & (logits.amax(-1) > logits.amin(-1)).all(1)
    valid &= (f[:, 0] * f[:, 1]).sum(1).abs() < .99999
    return f.mT, valid


def _features(key, anchors):
    logits = anchors.contiguous() @ key[0, :, 1:-64].float().mT
    return (*_columns(logits.softmax(-1)), logits)


def _time(x):
    # The harness groups four contiguous query heads per KV head.
    return x.reshape(8, 4, 64, -1).transpose(1, 2).flatten(1, 2)


def _pivots(x, q):
    centered = x - x.mean(-1, keepdim=True)
    norm = centered.square().sum(-1)
    peak, first = norm.max(1)
    heads = torch.arange(8, device=q.device)
    axis = centered[heads, first]
    weight = (centered @ axis[..., None]).squeeze(-1) / peak[:, None].clamp_min(1e-20)
    residual = (centered - weight[..., None] * axis[:, None]).square().sum(-1)
    other, second = residual.max(1)
    anchors = torch.stack((q[heads, first], q[heads, second]), 1)
    return anchors, (peak > 1e-16) & (other > 1e-6 * peak) & (first != second)


def _fit(x, error, f):
    d = x[:, :128] @ f
    g = d.mT @ d
    ridge = .025 * g.diagonal(dim1=1, dim2=2).sum(1)
    g.diagonal(dim1=1, dim2=2).add_(ridge[:, None])
    b, info = torch.linalg.solve_ex(g, d.mT @ error[:, :128])
    valid = (ridge > 1e-18) & (info == 0) & b.isfinite().all((1, 2))
    return b.masked_fill(~valid[:, None, None], 0), valid


def _proposal(source, current, query, diagnostic=False):
    k, v = source
    key, value = current
    q = query[:, :, -64:]
    a = support._logits(k, q, 64).softmax(-1)
    p = support._logits(key, q, 64).softmax(-1)
    error = _time(a @ v[0].float() - p @ value[0].float())
    x = _time(p[:, :, 1:-64])
    anchors, valid = _pivots(x[:, :128], _time(q[0]).float()[:, :128] * (128 ** -.5))
    qc, qs, ok = _quantize(anchors)
    f, full_rank, logits = _features(key, _decode(qc, qs))
    b, solved = _fit(x, error, f)
    valid &= ok & full_rank & solved
    if diagnostic:
        linear, usable = _columns(logits)
        alt, good = _fit(x, error, linear)
        test = error[:, 192:]
        rows = [test, test - (x[:, 192:] @ f) @ b, test - (x[:, 192:] @ linear) @ alt]
        score = torch.stack([r.square().sum((1, 2)) for r in rows], 1)
        keep = valid & usable & good
        return torch.cat((keep.float()[:, None], score.masked_fill(~keep[:, None], 0)), 1)

    old = value[0, :, 1:-64].float()
    residual = v[0, :, 1:-64].float() - old
    before = residual.square().sum((1, 2), dtype=torch.float64)
    cap = (before / old.size(1)).sqrt()
    peak = (f @ b).norm(dim=-1).amax(1)
    b = b * (cap / peak.clamp_min(1e-20)).clamp_max(1).float()[:, None, None]
    bc, bs, ok = _quantize(b)
    new = (old + f @ _decode(bc, bs)).bfloat16()
    change = new.float() - old
    after = (residual - change).square().sum((1, 2), dtype=torch.float64)
    ratio = change.norm(dim=-1).amax(1) / cap.clamp_min(1e-20)
    valid &= ok & (after < before) & (ratio <= 1)
    losses = [before, after]
    updated = error - x @ change
    for section in (slice(0, 128), slice(128, 192), slice(192, 256)):
        for e in (error, updated):
            losses.append(e[:, section].square().sum((1, 2), dtype=torch.float64))
    valid &= (losses[3] < losses[2]) & (losses[5] < losses[4])
    metrics = torch.stack([*losses, ratio, change.any(-1).sum(1)], 1)
    gain = (losses[4] - losses[5]).masked_fill(~valid, 0)
    return torch.cat((qc, bc), 1), torch.cat((qs, bs), 1), metrics, gain


def compare(kv, decoded, queries):
    rows = [_proposal(*args, diagnostic=True) for args in zip(kv, decoded, queries, strict=True)]
    count, base, softmax, linear = torch.cat(rows).double().sum(0).tolist()
    return dict(heads=int(count), base=base, softmax=softmax, linear=linear)


def repair(kv, current, queries, packet, limit, stats):
    layers = [_proposal(*args) for args in zip(kv, current, queries, strict=True)]
    code, step, metrics, gain = (torch.cat(parts).cpu() for parts in zip(*layers, strict=True))
    result = value_key._allocate(packet, code, step, gain, limit)
    ids = result[2][0].long() if result is not packet else []
    chosen = metrics[ids]
    if not torch.isfinite(chosen).all():
        raise ValueError("nonfinite readout correction")
    fields = ("v_before", "v_after", "fit_before", "fit_after", "select_before", "select_after",
              "test_before", "test_after")
    stats.update(zip(fields, chosen[:, :8].sum(0).tolist(), strict=True))
    stats.update(basis_heads=len(ids), eligible=int((gain > 0).sum()), changed=int(chosen[:, 9].sum()),
                 max_ratio=float(chosen[:, 8].max()) if len(ids) else 0., wire_sha256=stats["inner_sha256"])
    if len(ids):
        buf = io.BytesIO()
        torch.save(result, buf)
        assert stats["inner_bytes"] + 266 * len(ids) <= buf.tell() <= limit
        stats["wire_sha256"] = hashlib.sha256(buf.getbuffer()).hexdigest()
    return result


def apply(cache, patch):
    n, count = cache[0][0].size(2), 8 * len(cache)
    if (n < 193 or not isinstance(patch, tuple) or len(patch) != 3
            or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" or not t.is_contiguous()
                   for t in patch)
            or any(t.shape != (1, 8, n, 128) or t.dtype != torch.bfloat16 or not t.is_cuda
                   for pair in cache for t in pair)):
        raise ValueError("invalid query basis packet")
    ids, code, step = patch
    if (ids.ndim != 1 or ids.dtype != torch.int16 or not 0 < len(ids) <= count
            or (ids < 0).any() or (ids >= count).any() or len(ids.unique()) != len(ids)
            or code.shape != (len(ids), 4, 64) or code.dtype != torch.uint8
            or ((code & 15) == 15).any() or (code >> 4 == 15).any()
            or step.shape != (len(ids), 4) or step.dtype != torch.float16
            or not (step > 0).all() or not step.isfinite().all()):
        raise ValueError("invalid query basis factors")
    vectors = _decode(code, step)
    if not (vectors.abs().amax(-1) == 7 * step.float()).all():
        raise ValueError("noncanonical query basis vectors")
    dense = torch.zeros(count, 4, 128)
    dense[ids.long()] = vectors
    checks = []
    for (k, v), received in zip(cache, dense.cuda().split(8), strict=True):
        f, valid, _ = _features(k, received[:, :2])
        middle = v[0, :, 1:-64]
        new = (middle.float() + f @ received[:, 2:].contiguous()).bfloat16()
        active = received.any((1, 2))
        checks.append((~active | valid) & (active == (middle != new).any((1, 2))) & new.isfinite().all((1, 2)))
        middle.copy_(new)
    if not torch.stack(checks).all():
        raise ValueError("degenerate or ineffective query basis")
    return cache


def verify(kv, before, after, stats):
    changed, gains = [], []
    for (_, truth), (k, v), (key, value) in zip(kv, before, after, strict=True):
        assert torch.equal(k, key) and torch.equal(v[:, :, :1], value[:, :, :1])
        assert torch.equal(v[:, :, -64:], value[:, :, -64:])
        changed.append((v != value).any(-1))
        a = truth[0, :, 1:-64].float()
        gains.append([(a - t[0, :, 1:-64]).square().sum((1, 2), dtype=torch.float64) for t in (v, value)])
    mask = torch.cat(changed).flatten(0, 1)
    active = mask.any(-1)
    assert int(active.sum()) == stats["basis_heads"] and int(mask.sum()) == stats["changed"]
    old, new = (torch.cat(parts)[active] for parts in zip(*gains, strict=True))
    assert (new < old).all()
    for total, name in ((old, "v_before"), (new, "v_after")):
        assert abs(float(total.sum()) - stats[name]) <= 1e-9 * max(1., stats[name])


def check():
    k = torch.zeros(1, 8, 193, 128, device="cuda", dtype=torch.bfloat16)
    q = k.new_zeros((1, 32, 64, 128))
    rows = torch.arange(128, device="cuda")
    k[0, 0, 1:-64, 0] = 2 * (rows % 2) - 1
    k[0, 0, 1:-64, 1] = 2 * ((rows // 2) % 2) - 1
    q[0, 0, :, 0] = q[0, 1, :, 1] = 128 ** .5
    order = _time(torch.arange(32 * 64, device="cuda").view(32, 64, 1))
    assert order[0, [0, 1, 127, 128, 192], 0].tolist() == [0, 64, 223, 32, 48]
    source, base = [(k, k)], [(k, torch.zeros_like(k))]
    packet = (None, None)
    stats = dict(inner_bytes=0, inner_sha256="0" * 64)
    assert repair(source, base, [q], packet, 1, stats) is packet
    result = repair(source, base, [q], packet, 8192, stats)
    ids, code, step = result[2]
    assert ids.tolist() == [0] and stats["changed"] == 128 and stats["test_after"] < stats["test_before"]
    verify(source, base, apply([(k, torch.zeros_like(k))], result[2]), stats)
    q[:, :, -16:].zero_()
    repeated_fit = repair(source, base, [q], packet, 8192, stats)
    assert all(a.equal(b) for a, b in zip(result[2], repeated_fit[2], strict=True))
    q[:, 1].zero_()
    assert repair(source, base, [q], packet, 8192, stats) is packet
    repeated = code.clone()
    repeated[:, 1] = code[:, 0]
    for bad in ((ids, repeated, step), (ids, code | 15, step), (ids, code, step * 0),
                (ids, code, step * float("inf")), (ids + 8, code, step),
                tuple(t.repeat_interleave(2, dim=0) for t in result[2])):
        try:
            apply([(k, torch.zeros_like(k))], bad)
        except ValueError:
            continue
        raise AssertionError("accepted invalid query basis")
