"""Cross-fit a Nyström value map across token types and contiguous blocks."""

from collections import Counter
import hashlib

import torch

from notes.lag_pq import shared_adapter as shared


def _features(x, m):
    if not 2 <= m <= min(64, len(x)) or not torch.isfinite(x).all():
        return None
    x = x.double()
    x = (x - x.mean(0)) / x.std(0, unbiased=False).clamp_min(1e-6)
    index = (2 * torch.arange(m, device=x.device) + 1) * len(x) // (2 * m)
    distance = torch.cdist(x, x[index], compute_mode="donot_use_mm_for_euclid_dist")
    pairs = distance[index].triu(1)
    nonzero = pairs[pairs > 0]
    if not nonzero.numel():
        return None
    kernel = (-.5 * (distance / nonzero.median()).square()).exp()
    gram = kernel[index]
    gram.diagonal().add_(.001)
    lower, info = torch.linalg.cholesky_ex(gram)
    if info:
        return None
    return torch.linalg.solve_triangular(lower, kernel.T, upper=False).T.contiguous()


def _cells(ids):
    values = ids.tolist()
    counts = Counter(values)
    loads = [0] * 4
    groups = {}
    for token in sorted(counts, key=lambda t: (-counts[t], t)):
        group = min(range(4), key=loads.__getitem__)
        groups[token] = group
        loads[group] += counts[token]
    tokens = ids.new_tensor([groups[t] for t in values])
    blocks = torch.arange(len(ids), device=ids.device) * 4 // len(ids)
    return blocks * 4 + tokens


def _project(kv, current, basis):
    # Head weights depend only on the decoded packet, never on held residuals.
    gram = basis.new_zeros((shared.WIDTH, shared.WIDTH), dtype=torch.float64)
    cross = gram.new_zeros((kv[0][1].size(2) - 65, shared.WIDTH))
    scales = []
    for i in range(0, len(kv), 6):
        old = shared._middle(current[i:i+6])
        scale = old.square().sum(2).mean(1).sqrt().clamp_min(1e-6)
        scales.append(scale)
        residual = (shared._middle(kv[i:i+6]) - old) / scale[:, None, None]
        b = (basis[:, 8*i:8*(i+6)].double() / scale[None, :, None]).flatten(1)
        gram.addmm_(b, b.T)
        cross.addmm_(residual.transpose(0, 1).flatten(1), b.T)
    right = shared._whiten(gram)
    projected = cross @ right
    return projected @ right.T, torch.cat(scales), float(projected.square().sum())


def _fit(phi, target):
    h = phi.T @ phi
    h.diagonal().add_(.01 * h.diagonal().mean())
    return torch.linalg.solve(h, phi.T @ target).half().contiguous()


def _held(phi, target, cells):
    predicted = target.new_empty(target.shape, dtype=torch.float32)
    counts = []
    for i in range(16):
        test = cells == i
        if not test.any():
            continue
        train = (cells // 4 != i // 4) & (cells % 4 != i % 4)
        if not train.any():
            return None, []
        code = _fit(phi[train], target[train])
        if not torch.isfinite(code).all():
            return None, []
        predicted[test] = phi[test].float() @ code.float()
        counts.append([i, int(train.sum()), int(test.sum())])
    return predicted, counts


def _write(cache, coordinates, basis):
    delta = coordinates @ basis.flatten(1)
    result = []
    for (k, v), part in zip(cache, delta.split(1024, 1), strict=True):
        new = v.clone()
        new[0, :, 1:-64] = (v[0, :, 1:-64].float() + part.reshape(-1, 8, 128).transpose(0, 1)).bfloat16()
        result.append((k, new))
    if not torch.stack([torch.isfinite(v).all() for _, v in result]).all():
        return None
    return result


def _digest(phi):
    return hashlib.sha256(phi.cpu().numpy().tobytes()).hexdigest()


def _valid(code, n):
    return (isinstance(code, torch.Tensor) and code.device.type == "cpu" and code.dtype == torch.float16
            and code.layout == torch.strided and code.ndim == 2 and code.size(1) == shared.WIDTH
            and 2 <= len(code) <= min(n, 64) and code.is_contiguous()
            and bool(torch.isfinite(code).all() and code.any()))


def apply(cache, code, context):
    x, basis, _ = context
    if not _valid(code, len(x)):
        raise ValueError("invalid cross-fit coefficients")
    phi = _features(x, len(code))
    if phi is None:
        raise ValueError("unsupported landmarks")
    restored = _write(cache, phi.float() @ code.to(x.device).float(), basis)
    if restored is None:
        raise ValueError("nonfinite cross-fit update")
    return restored, _digest(phi)


def check_features(encoder, decoder):
    shared.check_features(encoder, decoder)
    stats = encoder.last_stats
    if stats["adapter"]:
        assert stats["map_sha256"] == decoder.map_sha256
        stats["decoded_map_sha256"] = decoder.map_sha256


def _errors(kv, current, held, scales):
    errors = scales.new_zeros((2, kv[0][1].size(2) - 65))
    for i in range(0, len(kv), 6):
        truth = shared._middle(kv[i:i+6])
        for row, cache in zip(errors, (current, held), strict=True):
            diff = (truth - shared._middle(cache[i:i+6])) / scales[8*i:8*(i+6), None, None]
            row += diff.square().sum((0, 2))
    return errors


def repair(kv, current, queries, packet, limit, stats, context):
    x, basis, digest, ids = context
    assert len(x) == len(ids) == kv[0][1].size(2) - 65
    m = max(0, min(64, len(x), (limit - stats["inner_bytes"] - 1024) // (2 * shared.WIDTH)))
    stats.update(adapter=False, feature_sha256=digest, adapter_sha256=stats["inner_sha256"],
                 landmarks=m, reason="unsupported", folds=[], projection=0., value_before=0.,
                 value_after=0., held_after=0., readout=[])
    phi = _features(x, m)
    if phi is None or not torch.isfinite(basis).all():
        return packet
    target, scales, projection = _project(kv, current, basis)
    if not torch.isfinite(target).all() or not projection > 0:
        return packet
    cells = _cells(ids.to(x.device))
    held, counts = _held(phi, target, cells)
    code = _fit(phi, target).cpu()
    if held is None or not _valid(code, len(x)):
        return packet
    trial = _write(current, held, basis)
    if trial is None:
        return packet
    errors = _errors(kv, current, trial, scales)
    del trial
    before, held_after = errors.sum(1).tolist()
    corrected = _write(current, phi.float() @ code.to(x.device).float(), basis)
    if corrected is None:
        return packet
    after, groups = shared._measure(kv, current, corrected, queries, scales)
    stats.update(folds=[row + errors[:, cells == row[0]].sum(1).tolist() for row in counts],
                 value_before=before, value_after=after, held_after=held_after, projection=projection,
                 readout=groups, map_sha256=_digest(phi))
    if held_after >= before:
        stats["reason"] = "held"
    elif not shared._improves(before, after, groups):
        stats["reason"] = "value" if after >= before else "readout"
    else:
        result = shared._pack(packet, code, limit, stats)
        stats["reason"] = "sent" if stats["adapter"] else "size"
        return result
    return packet


def check():
    ids = torch.arange(259, device="cuda") % 13
    x = torch.stack((ids, ids % 3), 1).float()
    assert _features(x * 0, 8) is None and _features(x, 1) is None
    phi = _features(x, 32)
    assert phi.shape == (259, 32) and torch.isfinite(phi).all()
    labels = _cells(ids)
    for t in ids.unique():
        assert (labels[ids == t] % 4).unique().numel() == 1
    y = torch.ones((len(ids), shared.WIDTH), device="cuda", dtype=torch.float64)
    pred, counts = _held(phi, y, labels)
    assert sum(row[2] for row in counts) == len(ids)
    cell = int(labels[0])
    altered = y.clone()
    altered[(labels // 4 == cell // 4) | (labels % 4 == cell % 4)] += 100
    other, _ = _held(phi, altered, labels)
    assert torch.equal(pred[labels == cell], other[labels == cell])
    assert _held(phi, y, labels // 4 * 4)[0] is None
    code = _fit(phi, y).cpu()
    assert _valid(code, len(x))
    for bad in (None, code.T, code.float(), code * 0, code * float("nan"), code.repeat(3, 1)):
        assert not _valid(bad, len(x))
    b = x.new_zeros((shared.WIDTH, 8, 128))
    b[0, :, 0] = 2
    b[1, :, 0] = 1
    v = x.new_ones((1, 8, len(x) + 65, 128), dtype=torch.bfloat16)
    cache = [(v, v)]
    truth = [(v, v.clone())]
    truth[0][1][:, :, 1:-64, 0] = 2
    target, _, _ = _project(truth, cache, b)
    torch.testing.assert_close(target @ b.flatten(1).double(), y[:, :1] * b[1].flatten().double())
    ctx = (x, b, "test")
    restored, digest = apply(cache, code, ctx)
    assert digest == _digest(phi)
    shared.verify(truth, cache, restored, {"adapter": True})
    stats = dict(inner_sha256="base", inner_bytes=1)
    assert repair(truth, cache, [], (1, None), 1024, stats, (*ctx, ids)) == (1, None)
    assert stats["reason"] == "unsupported"
    assert shared._pack((1, None), code, 1024, stats) == (1, None)
    queries = [x.new_zeros((1, 32, 64, 128))]
    packet = repair(truth, cache, queries, (1, None), 32768, stats, (*ctx, ids))
    assert stats["adapter"] and stats["held_after"] < stats["value_before"]
    updated, digest = apply(cache, packet[2], ctx)
    shared.verify(truth, cache, updated, stats)
    assert stats["map_sha256"] == digest
    assert repair(cache, cache, queries, (1, None), 32768, stats, (*ctx, ids)) == (1, None)
    assert not shared._improves(2., 1., [[2., 1.], [1., 1.], [2., 1.]])
