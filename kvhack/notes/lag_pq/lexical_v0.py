import hashlib
import io

import torch

from notes.lag_pq import response
from notes.latent_residual.conditional import layout


def check_tokens(body, tokens):
    labels, order, sizes = body[0][3][:3]
    expected = layout(tokens, 1)
    if not (labels.equal(tokens.cpu().short()) and order.equal(expected[0]) and sizes.equal(expected[1])):
        raise ValueError("V0 group mismatch")


def _groups(body, v):
    n, _, _, data = body[0]
    labels, order, sizes = data[:3]
    if (type(n) is not int or not 193 <= n <= 32768 or v.shape != (1, 8, n, 128)
            or v.dtype != torch.bfloat16 or not torch.isfinite(v).all()
            or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.dtype != torch.int16
                   or t.ndim != 1 or t.layout != torch.strided or not t.is_contiguous()
                   for t in (labels, order, sizes))
            or labels.numel() != n - 1 or not order.long().sort().values.equal(torch.arange(n - 1))
            or (sizes <= 0).any() or sizes.sum() != n - 1):
        raise ValueError("invalid V0 layout")
    ids = torch.repeat_interleave(sizes.long())
    tokens = labels[order.long()]
    if ((ids[1:] == ids[:-1]) & (tokens[1:] != tokens[:-1])).any():
        raise ValueError("mixed V0 labels")
    middle = order < n - 65
    counts = torch.bincount(ids[middle], minlength=len(sizes))
    keep = middle & (counts[ids] >= 2)
    # Number surviving groups in packet order, without coalescing 16-bit label collisions.
    lengths = counts[counts >= 2]
    return tuple(t.to(v.device) for t in (order[keep].long() + 1, lengths, torch.repeat_interleave(lengths)))


def _means(v, rows, lengths):
    values = v[0].transpose(0, 1)[rows].float()
    return values, torch.segment_reduce(values, "mean", lengths=lengths)


def _pack(index, step, q):
    codes = (q + 7).byte()
    bits = codes[:, ::2] | (codes[:, 1::2] << 4)
    return torch.cat((index.int().view(torch.uint8).reshape(-1, 4),
                      step.contiguous().view(torch.uint8).reshape(-1, 2), bits), 1).cpu()


def _unpack(code, groups):
    if (not isinstance(code, torch.Tensor) or code.device.type != "cpu" or code.dtype != torch.uint8
            or code.ndim != 2 or code.shape[1] != 70 or not 0 < len(code) <= groups * 8
            or code.layout != torch.strided or not code.is_contiguous() or code.storage_offset()
            or code.untyped_storage().nbytes() != code.numel()):
        raise ValueError("invalid V0 records")
    index = code[:, :4].flatten().clone().view(torch.int32).long()
    step = code[:, 4:6].flatten().clone().view(torch.float16).float()
    bits = code[:, 6:]
    q = torch.stack((bits & 15, bits >> 4), -1).flatten(1).float() - 7
    if ((index < 0).any() or (index >= groups * 8).any() or len(index.unique()) != len(index)
            or not torch.isfinite(step).all() or (step <= 0).any() or (q.abs().amax(1) != 7).any()):
        raise ValueError("invalid V0 ID, step or signed nibble")
    return index, q * step[:, None]


def apply(cache, body, code):
    v = cache[0][1]
    rows, lengths, group = _groups(body, v)
    index, delta = _unpack(code, len(lengths))
    old, means = _means(v, rows, lengths)
    mask = torch.zeros(means.shape[:2], device=v.device, dtype=torch.bool)
    index = index.to(v.device)
    mask.view(-1)[index] = True
    means.view(-1, 128)[index] += delta.to(v.device)
    new = means.bfloat16()[group]
    changed = torch.segment_reduce((new != old).any(-1).float(), "max", lengths=lengths)
    if not torch.isfinite(new).all() or not changed[mask].all():
        raise ValueError("ineffective or nonfinite V0 prototype")
    v[0].transpose(0, 1)[rows] = torch.where(mask[group, :, None], new, old.bfloat16())
    return cache


def repair(kv, decoded, packet, limit, stats):
    v, source = decoded[0][1], kv[0][1]
    rows, lengths, group = _groups(packet[0], v)
    if source.dtype != v.dtype or source.shape != v.shape or not torch.isfinite(source).all():
        raise ValueError("invalid source V0")
    stats.update(prototypes=0, repeated=len(lengths), eligible=0, touched=0, changed_v0=0,
                 v0_source=0., v0_before=0., v0_average=0., v0_paid=0., v0_gain=0.,
                 wire_sha256=stats["inner_sha256"])
    if not len(lengths):
        return packet
    old, means = _means(v, rows, lengths)
    x, target = _means(source, rows, lengths)
    truth = torch.segment_reduce(x.double(), "mean", lengths=lengths)
    stats["v0_source"] = float((x - truth[group]).square().sum())
    residual = target - means
    step = (residual.abs().amax(-1) / 7).half()
    valid = (step > 0) & torch.isfinite(step)
    scale = step.float().masked_fill(~valid, 1)
    q = (residual / scale[..., None]).round().clamp(-7, 7)
    valid &= q.abs().amax(-1) == 7
    paid = (means + q * scale[..., None]).bfloat16()[group]

    def loss(y):
        return torch.segment_reduce((x.double() - y).square().sum(-1), "sum", lengths=lengths)

    before, average, after = loss(old), loss(means.bfloat16()[group]), loss(paid)
    norm = source[0, :, 1:-64].double().square().sum(-1).mean(1).clamp_min(1e-12)
    gain = (torch.minimum(before, average) - after) / norm
    if not torch.isfinite(gain).all():
        raise ValueError("nonfinite V0 gain")
    score = gain.masked_fill(~valid, 0).flatten()
    ids = score.argsort(descending=True, stable=True)
    ids = ids[score[ids] > 0]
    stats["eligible"] = len(ids)
    if not len(ids):
        return packet
    codes = _pack(ids, step.flatten()[ids], q.view(-1, 128)[ids])
    lo, hi = 0, min(len(ids), max(0, (limit - stats["inner_bytes"]) // 70))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if response._size((*packet, codes[:mid].clone())) <= limit:
            lo = mid
        else:
            hi = mid - 1
    if not lo:
        return packet
    code = codes[:lo].clone()
    selected, received = _unpack(code, len(lengths))
    take = ids[:lo]
    assert selected.equal(take.cpu())
    restored = (means.view(-1, 128)[take] + received.to(v.device)).bfloat16()
    assert restored.equal((means + q * scale[..., None]).bfloat16().view(-1, 128)[take])
    changed = torch.segment_reduce((paid != old).any(-1).float(), "sum", lengths=lengths)
    assert (changed.flatten()[take] > 0).all()
    result = (*packet, code)
    buf = io.BytesIO()
    torch.save(result, buf)
    assert buf.tell() <= limit
    stats.update(prototypes=lo, touched=int(lengths[take // 8].sum()),
                 changed_v0=int(changed.flatten()[take].sum()),
                 v0_before=float(before.flatten()[take].sum()), v0_average=float(average.flatten()[take].sum()),
                 v0_paid=float(after.flatten()[take].sum()), v0_gain=float(score[take].sum()),
                 wire_sha256=hashlib.sha256(buf.getbuffer()).hexdigest())
    return result


def verify(kv, before, after, stats):
    for i, ((k, v), (key, value)) in enumerate(zip(before, after, strict=True)):
        assert k.equal(key)
        if i:
            assert v.equal(value)
        else:
            assert v[:, :, :1].equal(value[:, :, :1]) and v[:, :, -64:].equal(value[:, :, -64:])
            assert int((v != value).any(-1).sum()) == stats["changed_v0"]
            x = kv[0][1].double()
            actual = (x - v).square().sum() - (x - value).square().sum()
            assert abs(float(actual) - (stats["v0_before"] - stats["v0_paid"])) < 1e-6


def check():
    tokens = torch.arange(192) + 100
    tokens[[0, 2, 5, 128]] = 1
    tokens[[1, 4]] = 65537
    tokens[-2:] = 2
    order, sizes = layout(tokens, 1)
    body = (193, 1., None, (tokens.short(), order, sizes)), None
    check_tokens(body, tokens)
    packet = body, None
    v = torch.zeros(1, 8, 193, 128, device="cuda", dtype=torch.bfloat16)
    x = v.clone()
    x[0, 0, [1, 3, 6], 0] = 128
    v[0, 0, [1, 3, 6], 0] = torch.tensor([128, 129, 129], device=v.device, dtype=v.dtype)
    x[0, 1, [2, 5], 0] = -7
    v[0, 2, [2, 5], 0] = torch.tensor([-1, 1], device=v.device, dtype=v.dtype)
    v[0, 3, 4, 0] = 5
    kv, cache = [(v, x)], [(v, v)]
    stats = dict(inner_bytes=response._size(packet), inner_sha256="unused")
    limit = response._size((*packet, torch.zeros(2, 70, dtype=torch.uint8)))
    result = repair(kv, cache, packet, limit, stats)
    assert stats["repeated"] == stats["eligible"] == stats["prototypes"] == 2
    assert stats["v0_source"] == stats["v0_paid"] == 0
    assert stats["v0_before"] == 100 and stats["v0_average"] == 101 and stats["touched"] == 5
    code = result[2]
    restored = apply([(v, v.clone())], body, code)
    verify(kv, cache, restored, stats)
    assert restored[0][1][0, 0, [1, 3, 6], 0].eq(128).all()
    assert restored[0][1][0, 1, [2, 5], 0].eq(-7).all()
    assert restored[0][1][0, 2:].equal(v[0, 2:])
    assert repair(kv, cache, packet, stats["inner_bytes"], stats) is packet
    assert repair(cache, cache, packet, limit, stats) is packet
    unique = torch.arange(192)
    plain = (((193, 1., None, (unique.short(), *layout(unique, 1))), None), None)
    assert repair(kv, cache, plain, limit, stats) is plain and stats["repeated"] == 0
    try:
        check_tokens(body, tokens.short())
    except ValueError:
        pass
    else:
        raise AssertionError("collapsed a full-token collision")
    bad = [code[:0], code[:1], code[:, 1:], code.float(), code[:1].repeat(2, 1)]
    for a, b, fill in ((0, 4, 255), (4, 6, 0), (4, 6, 255), (6, 70, 119), (6, 7, 255)):
        corrupt = code.clone()
        corrupt[0, a:b] = fill
        bad.append(corrupt)
    for wire in bad:
        try:
            apply([(v, v.clone())], body, wire)
        except ValueError:
            continue
        raise AssertionError("accepted invalid V0 record")
