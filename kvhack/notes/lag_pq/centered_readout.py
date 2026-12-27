"""Choose one #404 record per row using the centered uniform-attention differential."""

import torch

from notes.lag_pq import disjoint_side, omitted_side as side


def unchanged(first, stats):
    size, digest = disjoint_side._fingerprint(first)
    stats.update(first_wire=size, first_sha256=digest, packed_sha256=digest,
                 readout_rows=stats["side_rows"], reweighted=0, sign_changes=0,
                 physical_gain=stats["side_before"] - stats["side_after"],
                 reselect_gain=0., fixed_gain=0., readout_gain=0., readout_before=0.)
    return first


def _center(r, weight):
    mass = weight.sum()
    return (weight * r).sum(0) / torch.where(mass > 0, mass, 1.)


def _metric(original, queries, key):
    layer, kind, head = key
    if kind:
        return None
    values = original[layer][1][0, head].double()
    weight = (values - values.mean(0)).square().sum(1, keepdim=True)
    q = queries[layer][0, 4*head:4*head+4, -64:-16].reshape(192, 128).double()
    return weight, (q.T @ q) / (192 * 128)


def _multiply(x, metric):
    if metric is None:
        return x
    weight, moment = metric
    return (x @ moment) * weight[1:-64]


def _measure(frozen, basis, original, cache, patch, metrics):
    # Decode the real BF16 writes, including the old winners when fixing the center.
    touched = {(layer, kind) for layer, kind, _ in metrics}
    restored = [[x.clone() if (i, j) in touched else x for j, x in enumerate(pair)]
                for i, pair in enumerate(cache)]
    side.apply(frozen, basis, restored, patch[0][1][0], patch[2])
    centers = {}
    physical = loss = 0.
    for key, metric in metrics.items():
        layer, kind, head = key
        r = original[layer][kind][0, head].double() - restored[layer][kind][0, head].double()
        physical = physical + r[1:-64].square().sum()
        if metric is None:
            loss = loss + r.square().sum()
        else:
            weight, moment = metric
            centers[key] = _center(r, weight)
            x = r - centers[key]
            loss = loss + (weight * x * (x @ moment)).sum()
    return centers, loss, physical


def _compare(frozen, rot, entries, original, cache, metrics, centers, data):
    m = len(data)
    shifts = torch.arange(8, device=data.device, dtype=torch.uint8)
    old = torch.where(((data[:, 2:, None] >> shifts) & 1).flatten(1).bool(), 1., -1.)
    step = data[:, :2].contiguous().view(torch.float16).float()
    signs = torch.empty_like(old)
    updates = []
    for entry in entries:
        key, cols, matrix = entry
        current = side._middle(cache, key).float()
        y = side._middle(original, key).double() - current.double()
        if not key[1]:
            y -= centers[key]
        target = _multiply(y, metrics[key])
        projection = target if key[1] else frozen.rope(target[:, None], *rot, inverse=True)[:, 0]
        signs[:, cols] = torch.where(projection @ matrix.double().T >= 0, 1., -1.)
        updates.append((entry, current, target))

    dot = torch.zeros(m, device=data.device, dtype=torch.float64)
    norm = torch.zeros_like(dot)
    directions = []
    for entry, _, target in updates:
        u = side._direction(frozen, rot, signs, entry)
        dot += (u * target).sum(1)
        norm += (u * _multiply(u.double(), metrics[entry[0]])).sum(1)
        directions.append(u)
    scale = (dot / norm).half()
    scale.masked_fill_(~torch.isfinite(scale) | (scale <= 0) | (norm <= 0), 0)
    bits = ((signs > 0).byte().view(m, 12, 8) << shifts).sum(2).byte()
    proposed = torch.cat((scale.view(torch.uint8).view(m, 2), bits), 1)

    gains = torch.zeros(2, m, device=data.device, dtype=torch.float64)
    for (entry, current, target), u in zip(updates, directions, strict=True):
        for i, delta in enumerate((step * side._direction(frozen, rot, old, entry), scale.float()[:, None] * u)):
            write = (current + delta).bfloat16().double() - current.double()
            gains[i] += (write * (2 * target - _multiply(write, metrics[entry[0]]))).sum(1)
    return gains, proposed


def _select(scores, paid, count):
    best, group = scores.masked_fill(paid, 0.).max(1)
    rows = best.argsort(descending=True, stable=True)[:count]
    rows = rows[best[rows] > 0]
    return (4 * rows + group[rows]).int(), float(best[rows].sum())


def replace(frozen, basis, original, cache, queries, first, paid, payloads, stats):
    unchanged(first, stats)
    if len(first) == 2:
        return first
    ids, records = first[2]
    assert torch.equal(payloads.flatten(0, 1)[ids.long()], records)
    groups = side._groups(basis)
    keys = dict.fromkeys(key for group in groups for key, _, _ in group)
    metrics = {key: _metric(original, queries, key) for key in keys}
    centers, baseline, _ = _measure(frozen, basis, original, cache, first, metrics)
    rot = side._rotation(frozen, len(paid) + 65)
    data = payloads.cuda()
    comparisons = [_compare(frozen, rot, group, original, cache, metrics, centers, data[:, g])
                   for g, group in enumerate(groups)]
    gains = torch.stack([v for v, _ in comparisons], 2).cpu()
    if not torch.isfinite(gains).all():
        raise ValueError("nonfinite centered gains")
    old, weighted = gains
    locked = float(old.flatten()[ids.long()].sum())
    _, control = _select(old, paid, len(ids))
    chosen, score = _select(torch.maximum(old, weighted), paid, len(ids))
    tol = 1e-10 * max(1., float(baseline))
    if not locked <= control + tol or control > score + tol:
        raise ValueError("inconsistent centered selection")
    if not len(chosen) or score <= locked + tol:
        return first
    idx = chosen.long()
    use = (weighted > old).flatten()[idx]
    raw = payloads.flatten(0, 1)[idx]
    proposal = torch.stack([p for _, p in comparisons], 1).cpu().flatten(0, 1)[idx]
    result = torch.where(use[:, None], proposal, raw)
    packet = (*first[:2], (chosen, result))
    size, digest = disjoint_side._fingerprint(packet)
    if size > min(stats["first_wire"], 244 * (len(paid) + 65)):
        return first
    new_centers, loss, physical = _measure(frozen, basis, original, cache, packet, metrics)
    shift = 0.
    for key, t in centers.items():
        weight, moment = metrics[key]
        z = new_centers[key] - t
        shift = shift + weight.sum() * (z @ moment @ z)
    torch.testing.assert_close(float(baseline - loss), float(score - locked + shift), rtol=1e-7, atol=tol)
    if not float(baseline - loss) > tol:
        return first
    stats.update(packed_sha256=digest, readout_rows=len(chosen), reweighted=int(use.sum()),
                 sign_changes=int((raw[:, 2:] != result[:, 2:]).any(1).sum()),
                 reselect_gain=control-locked, fixed_gain=score-locked,
                 readout_before=float(baseline), readout_gain=float(baseline-loss),
                 physical_gain=stats["side_before"] - float(physical))
    return packet


def check(frozen):
    r = torch.tensor([[5.], [2.], [0.]], device="cuda", dtype=torch.float64)
    weight = torch.ones_like(r)
    t = _center(r, weight)
    old = torch.zeros_like(r)
    wrong = torch.cat((t.expand(2, 1), old[2:]))
    assert (wrong-t).square().sum() < (old-t).square().sum()
    assert (wrong-_center(wrong, weight)).square().sum() > 0
    torch.testing.assert_close(_center(r+7, weight), t+7)
    assert _center(r, weight*0).item() == 0

    n = 197
    zero = torch.zeros(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
    q = torch.zeros(1, 32, 64, 128, device="cuda")
    k, v = zero.clone(), zero.clone()
    a = q.new_zeros(48, 128)
    a[0, 0] = 1.
    basis = [(0, None, None, a), (8, None, None, a),
             (9, None, None, q.new_zeros(288, 128))]
    mask = torch.zeros(n // 2, dtype=torch.uint8)
    inner = ((None, (mask,)), None)
    stats = {}

    def trial(limit=8192):
        return side.repair(frozen, basis, [(k, v)], [(zero, zero)], inner, limit, stats, readout_queries=[q])

    assert trial() is inner
    k[0, 0, 1, 0] = 6
    v[0, 0, 1, 0] = 1
    assert trial(1) is inner
    mask[0] = 1
    assert trial() is inner
    mask.zero_()
    packet = trial()
    assert stats["reweighted"] == 1 and stats["readout_gain"] > 0
    assert packet[2][0].tolist() == [0]
    (_, fixed), = side.apply(frozen, basis, [(zero.clone(), zero.clone())], mask, packet[2])
    assert torch.equal(fixed, v)
    k.zero_()
    basis[0] = (0, None, None, torch.zeros_like(a))
    assert len(trial()) == 3 and stats["first_sha256"] == stats["packed_sha256"]
    basis[0] = (0, None, None, a)
    q[:, :4, :48, 0] = 8
    k[0, 0, 1:5, 0] = q.new_tensor([6., -3., 2., -4.])
    v[0, 0, 1:5, 0] = q.new_tensor([1., 3., 1., -2.])
    v[0, 0, -1, 0] = 7
    packet = trial()
    assert stats["readout_gain"] > 0
    prior = side.repair(frozen, basis, [(k, v)], [(zero, zero)], inner, 8192, {})
    def measure(p):
        (x, y), = side.apply(frozen, basis, [(zero.clone(), zero.clone())], mask, p[2])
        l = (v.double() - v.double().mean(2, keepdim=True))[0, 0, :, 0].square()
        e = (k.double()-x.double())[0, 0, :, 0]
        return float((v.double()-y.double()).square().sum() + .5 * (l * (e - l.dot(e)/l.sum()).square()).sum())
    torch.testing.assert_close(measure(prior) - measure(packet), stats["readout_gain"], rtol=1e-8, atol=1e-8)
    q[:, :, -16:] = 100
    assert disjoint_side._fingerprint(trial()) == disjoint_side._fingerprint(packet)
    v.zero_()
    trial()
    assert stats["readout_gain"] == 0
