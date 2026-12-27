"""Fit one cross-head value correction inside the frozen predictor space."""

import copy
import hashlib
import io

import torch


RANK = 8
WIDTH = 192


def read(codec, decode, packet):
    reader = copy.copy(codec)
    reader.predictor_capture = []
    cache = decode(reader, packet)
    (z, basis, gains), = reader.predictor_capture
    scale = torch.cat([block[4].reshape(-1, 128) for block in codec.blocks])
    physical = basis.view(WIDTH, 288, 128) * (scale * gains)
    digest = hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest()
    return cache, (z[:-64], physical, digest)


def check_features(encoder, decoder):
    assert encoder.last_stats["feature_sha256"] == decoder.feature_sha256
    encoder.last_stats["decoded_feature_sha256"] = decoder.feature_sha256


def _whiten(gram):
    values, vectors = torch.linalg.eigh(gram)
    keep = values > values[-1].clamp_min(0) * 1e-6
    return vectors[:, keep] * values[keep].rsqrt()


def _solve(h, j, cross):
    left, right = _whiten(h), _whiten(j)
    if min(left.size(1), right.size(1)) == 0:
        return None, 0., 0.
    # In these retained coordinates both synthesis maps are isometries.
    u, s, vh = torch.linalg.svd(left.T @ cross @ right, full_matrices=False, driver="gesvd")
    total, top = float(s.square().sum()), float(s[:RANK].square().sum())
    if len(s) < RANK or s[RANK - 1] <= s[0] * 1e-12:
        return None, total, top
    root = s[:RANK].sqrt()
    a = (left @ u[:, :RANK]) * root
    b = root[:, None] * (vh[:RANK] @ right.T)
    balance = torch.exp2((.5 * (b.abs().amax(1).log2() - a.abs().amax(0).log2())).round())
    code = tuple(t.half().contiguous().cpu() for t in (a * balance, b / balance[:, None]))
    return code if _valid(code) else None, total, top


def _valid(code):
    return (isinstance(code, tuple) and len(code) == 2 and
            all(isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.dtype == torch.float16
                and t.shape == shape and t.is_contiguous() and torch.isfinite(t).all()
                and (t != 0).any(dim=axis).all()
                for t, shape, axis in zip(code, ((WIDTH, RANK), (RANK, WIDTH)), (0, 1), strict=True)))


def _middle(cache):
    return torch.cat([v[0, :, 1:-64] for _, v in cache]).double()


def _fit(kv, current, x, basis):
    x = x.double()
    j = x.new_zeros((WIDTH, WIDTH))
    cross = torch.zeros_like(j)
    energy = x.new_zeros(())
    scales = []
    for i in range(0, len(kv), 6):
        truth = _middle(kv[i:i+6])
        scale = truth.square().sum(2).mean(1).sqrt().clamp_min(1e-6)
        scales.append(scale)
        r = (truth - _middle(current[i:i+6])) / scale[:, None, None]
        c = (basis[:, 8*i:8*(i+6)].double() / scale[None, :, None]).flatten(1)
        j.addmm_(c, c.T)
        cross.addmm_(x.T @ r.transpose(0, 1).flatten(1), c.T)
        energy += r.square().sum()
    return _solve(x.T @ x, j, cross), torch.cat(scales), float(energy)


def apply(cache, code, context):
    x, basis, _ = context
    if not _valid(code) or len(x) < 128:
        raise ValueError("invalid shared adapter")
    a, b = (t.to(device=x.device, dtype=x.dtype) for t in code)
    update = (x @ a) @ (b @ basis.flatten(1))
    result = []
    for (k, v), part in zip(cache, update.split(1024, 1), strict=True):
        new = v.clone()
        new[0, :, 1:-64] = (v[0, :, 1:-64].float() + part.reshape(-1, 8, 128).transpose(0, 1)).bfloat16()
        result.append((k, new))
    if not torch.isfinite(update).all():
        raise ValueError("nonfinite shared adapter update")
    return result


def _weights(q, keys, future):
    scores = q @ torch.cat([k[0] for k, _ in keys]).float().mT
    scores[:, :, -64:].masked_fill_(future, -torch.inf)
    return scores.softmax(-1)


def _measure(kv, current, updated, queries, scales):
    error = scales.new_zeros(())
    metrics = scales.new_zeros((4, 64))
    pos = torch.arange(64, device=scales.device)
    future = pos > pos.repeat_interleave(4)[:, None]
    for i in range(0, len(kv), 6):
        window = slice(i, i+6)
        scale = scales[8*i:8*(i+6), None, None]
        error += ((_middle(kv[window]) - _middle(updated[window])) / scale).square().sum()
        q = torch.cat([t[0, :, -64:].reshape(8, 4, 64, 128) for t in queries[window]])
        q = q.transpose(1, 2).flatten(1, 2).float() * (128 ** -.5)
        v, old, new = [torch.cat([t[0] for _, t in cache[window]]).float()
                       for cache in (kv, current, updated)]
        truth = _weights(q, kv[window], future) @ v
        weights = _weights(q, current[window], future)
        before, after, fixed = (weights @ t for t in (old, new, v))
        for row, diff in zip(metrics, (truth - before, truth - after, fixed - before, fixed - after), strict=True):
            row += (diff.double() / scale).square().sum((0, 2)).view(64, 4).sum(1)
    return float(error), torch.stack([m.sum(1) for m in metrics.split((24, 24, 16), 1)]).tolist()


def _improves(before, after, groups):
    return after < before and all(row[1] < row[0] for row in groups[:2])


def _pack(packet, code, limit, stats):
    wire = io.BytesIO()
    torch.save((*packet, code), wire)
    if wire.tell() > limit:
        return packet
    stats.update(adapter=True, adapter_sha256=hashlib.sha256(wire.getbuffer()).hexdigest())
    return (*packet, code)


def repair(kv, current, queries, packet, limit, stats, context):
    x, basis, digest = context
    (code, total, top), scales, before = _fit(kv, current, x, basis)
    stats.update(adapter=False, feature_sha256=digest, adapter_sha256=stats["inner_sha256"],
                 projection=total, top8=top, value_before=before, value_after=before, readout=[])
    if code is not None:
        updated = apply(current, code, context)
        after, groups = _measure(kv, current, updated, queries, scales)
        stats.update(value_after=after, readout=groups)
        if _improves(before, after, groups):
            return _pack(packet, code, limit, stats)
    return packet


def verify(kv, before, restored, stats):
    changed = False
    for (k, v), (new_k, new_v) in zip(before, restored, strict=True):
        assert torch.equal(k, new_k)
        assert torch.equal(v[:, :, :1], new_v[:, :, :1])
        assert torch.equal(v[:, :, -64:], new_v[:, :, -64:])
        changed |= not torch.equal(v, new_v)
    assert changed == stats["adapter"]


def check():
    eye = torch.eye(WIDTH, device="cuda", dtype=torch.float64)
    gram = eye.clone()
    gram[10:] = 0
    cross = torch.diag(eye.new_tensor([9., 8., 7., 6., 5., 4., 3., 2., 1.] + [0.] * (WIDTH - 9)))
    for scale in (1., 8.):
        code, total, top = _solve(gram * scale**2, gram, cross * scale)
        assert abs(total - 285) < 1e-8 and abs(top - 284) < 1e-8
        a, b = (t.double().cuda() for t in code)
        torch.testing.assert_close((scale * a @ b)[:8], cross[:8], rtol=.002, atol=1e-6)
        assert (a @ b)[8:].abs().max() < 1e-6
    x = torch.cat((eye, eye))
    assert _solve(x.T @ x, gram, x.T @ torch.cat((cross, -cross))) == (None, 0., 0.)
    assert _solve(gram * 0, gram, cross) == (None, 0., 0.)
    assert _solve(gram, gram, eye[:, :7] @ eye[:7])[0] is None
    a, b = code
    for bad in (None, (), (a, b.T), (a.float(), b), (a * 0, b), (a, b * float("nan"))):
        assert not _valid(bad)
    packet = (1, None)
    assert _pack(packet, code, 6144, {}) is packet
    assert len(_pack(packet, code, 16384, {})) == 3
    assert _improves(2, 1, [[2, 1], [2, 1], [1, 100]])
    assert not _improves(2, 1, [[2, 1], [1, 1], [2, 1]])
    same = (eye.float() + 1e-5 * eye.float()).bfloat16()
    assert torch.equal(same, eye.bfloat16()) and not _improves(1, 1, [[2, 1]] * 3)
    basis = eye.new_zeros((WIDTH, 8, 128)).float()
    basis[:8, :, 0] = eye[:8, :8].float()
    context = eye.float(), basis, None
    zeros = eye.new_zeros((1, 8, WIDTH + 65, 128)).bfloat16()
    base = [(zeros, zeros)]
    target = apply(base, code, context)
    queries = [eye.new_zeros((1, 32, 64, 128)).float()]
    stats = {"inner_sha256": "control"}
    sent = repair(target, base, queries, packet, 16384, stats, context)
    assert stats["adapter"] and stats["value_after"] < .001 * stats["value_before"]
    verify(target, base, apply(base, sent[2], context), stats)
    assert repair(target, base, queries, packet, 6144, stats, context) is packet
    assert not stats["adapter"]
    q = eye.new_zeros((1, 256, 128)).float()
    k = q[:, :66].unsqueeze(0)
    pos = torch.arange(64, device=q.device)
    p = _weights(q, [(k, None)], pos > pos.repeat_interleave(4)[:, None])
    torch.testing.assert_close(p[0, 0, :3], q.new_full((3,), 1/3))
    assert not p[0, :4, 3:].any() and (p[0, -1] > 0).all()
