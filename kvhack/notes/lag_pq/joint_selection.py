"""Choose sparse V corrections that remain useful after projected reads overlap."""

import hashlib
import io

import torch

from notes.lag_pq import omitted_side, projected_value, signs


def _views(keys, q, positions):
    return _attention(keys, q.index_select(2, positions), positions)


def _attention(keys, q, positions):
    n = keys.size(2)
    query = q[0].reshape(8, -1, 128).float() * (128 ** -.5)
    logits = (query @ keys[0].float().mT).view(8, 4, len(positions), n)
    t = torch.arange(n, device=q.device)
    full = logits.masked_fill(t > positions[:, None], -torch.inf).softmax(-1)
    far = full.masked_fill((t == 0) | (t > positions[:, None] - 64), 0)
    return torch.stack((full, far))


def _read(p, v, weight):
    values = p.flatten(2, 3) @ v[0].float()
    return values.view(2, 32, p.size(3), 128).transpose(1, 2).flatten(2) @ weight.T


def _shortlist(v, decoded, attention):
    old = decoded[0, :, 1:-64].float()
    error = v[0, :, 1:-64].float() - old
    scale = error.abs().mean(-1, keepdim=True).half().float()
    delta = (old + torch.where(error >= 0, scale, -scale)).bfloat16().float() - old
    gain = (delta * (2 * error - delta)).sum(-1, dtype=torch.float64)
    exposure = attention[1, :, :, :64, 1:-64].square().sum((1, 2), dtype=torch.float64)
    score = (gain * exposure).flatten()
    score.masked_fill_(~torch.isfinite(score) | (score <= 0), 0)
    ids = score.argsort(descending=True, stable=True)[:256]
    h, t = ids // old.size(1), ids % old.size(1)
    return ids, score[ids], error[h, t], delta[h, t], gain[h, t], (exposure > 0).sum()


def _terms(x, u, residual):
    # Flatten in record, stream order for both Grams. Views never mix.
    m = len(u)
    xf, uf = x.flatten(1, 2), u.flatten(0, 1)
    b = 2 * ((xf @ residual) * uf).view(2, m, -1).sum(2, dtype=torch.float64)
    products = (xf @ xf.mT) * (uf @ uf.T)
    gram = products.view(2, m, 4, m, 4).sum((2, 4), dtype=torch.float64)
    return b, gram


def _bounds(b, gram, eligible):
    gain = b - gram.diagonal(dim1=1, dim2=2)
    positive = eligible & (gain > 0).all(0) & gain.isfinite().all(0)
    # Record ids are sorted. Charge each positive edge once, to its later endpoint.
    rank = gain[1].argsort(descending=True, stable=True).argsort()
    earlier = (rank[:, None] > rank) & positive
    lower = gain - 2 * gram.clamp_min(0).masked_fill(~earlier, 0).sum(2)
    keep = positive & (lower > 0).all(0) & lower.isfinite().all(0)
    return lower.masked_fill(~keep, 0), positive


def _positions(n, device):
    fit = 64 + (2 * torch.arange(64, device=device) + 1) * (n - 96) // 128
    return torch.cat((fit, torch.arange(n - 32, n, device=device)))


def _layer(original, decoded, q, weight, positions, factors=None, student=None):
    k, v = original
    key, value = decoded
    weight = weight.float()
    p = _views(k, q, positions)
    a = _views(key, q, positions) if student is None else _attention(key, student, positions)
    teacher = _read(p, v, weight)
    residual = teacher - _read(a, value, weight)
    energy = teacher[0, :64].double().square().sum()
    ids, score, error, delta, physical, exposed = _shortlist(v, value, a)
    ids, order = ids.sort()
    h, t = ids // (k.size(2) - 65), ids % (k.size(2) - 65) + 1
    x = a.permute(1, 4, 0, 2, 3)[h, t].transpose(0, 1)
    rows = torch.zeros(len(ids), 8, 128, device=q.device)
    valid = score[order] > 0
    rows[torch.arange(len(ids), device=q.device), h] = delta[order].masked_fill(~valid[:, None], 0)
    blocks = weight.T.reshape(8, 4, 128, -1)
    u = torch.einsum("ahd,hrdo->aro", rows, blocks)
    b, gram = _terms(x[..., :64], u, residual[:, :64])
    lower, positive = _bounds(b, gram, valid)
    if factors is not None:
        factors.append((u, positive))
    priority = torch.where(energy > 0, lower.amin(0) / energy, 0.)
    counts = torch.stack((exposed, valid.sum(), positive.sum(), (priority > 0).sum()))
    old = value[0, h, t]
    return ids, priority, error[order], counts, (x, rows, residual, b, gram, lower, physical[order], old)


def _measure(layer, weight, paid, *, exchanged=False):
    x, rows, residual, b, gram, lower, physical, _ = layer
    included = paid[:, None] & paid
    interactions = gram.masked_fill(~included, 0)
    linear = b.masked_fill(~paid, 0)
    predicted = linear.sum(1) - interactions.sum((1, 2))
    bound = lower.masked_fill(~paid, 0).sum(1)
    if exchanged:
        # Outside the original pool, charge every positive edge of the transmitted set.
        bound = linear.sum(1) - interactions.clamp_min(0).sum((1, 2))
    # Sum actual value changes before projecting, independently of the factorized Gram.
    read = torch.einsum("varq,ahd->vqhrd", x, rows.masked_fill(~paid[:, None, None], 0))
    change = read.flatten(2) @ weight.float().T
    gains = (change * (2 * residual - change)).sum(2, dtype=torch.float64)
    direct = gains[:, :64].sum(1)
    scale = linear.abs().sum(1) + interactions.abs().sum((1, 2))
    # FP32 products use different reduction orders on the two paths.
    tolerance = 5e-5 * scale + 1e-10
    ok = ((direct - predicted).abs() <= tolerance) & (direct + tolerance >= bound)
    ok &= (direct > 0) | ~paid.any()
    return torch.cat((bound, predicted, direct, gains[:, 64:].sum(1),
                      physical.masked_fill(~paid, 0).sum().view(1), ok.all().view(1)))


def _verify(result, metrics, sent):
    old = torch.cat([layer[-1] for layer in metrics])[sent].float()
    actual = (old + signs.unpack(result[2][1])).bfloat16().float() - old
    proposed = torch.cat([layer[1].sum(1) for layer in metrics])[sent]
    if not torch.equal(actual, proposed):
        raise ValueError("packed signs changed the scored BF16 write")
    buf = io.BytesIO()
    torch.save(result, buf)
    return hashlib.sha256(buf.getbuffer()).hexdigest(), buf.tell()


def repair(kv, decoded, queries, packet, limit, stats, model, *, exchange=None, student=None):
    n = kv[0][0].size(2)
    if any(q.shape != (1, 32, n, 128) for q in queries):
        raise ValueError("expected complete prefix queries")
    positions = _positions(n, queries[0].device)
    weights = [layer.self_attn.o_proj.weight for layer in model.model.layers]
    factors = [] if exchange else None
    if student is None:
        student = [None] * len(kv)
    layers = [_layer(o, d, q, w, positions, factors, probe)
              for o, d, q, w, probe in zip(kv, decoded, queries, weights, student, strict=True)]
    ids, priority, errors, counts, metrics = zip(*layers, strict=True)
    scores = torch.cat(priority)
    order = scores.argsort(descending=True, stable=True)[:max(0, limit - stats["inner_bytes"]) // 22]
    chosen = order[scores[order] > 0]
    result = packet
    paid = torch.zeros_like(scores, dtype=torch.bool)
    if len(chosen):
        index = torch.cat([idx + i * 8 * (n - 65) for i, idx in enumerate(ids)])
        data = signs.pack(torch.cat(errors)[chosen])
        result = omitted_side._allocate(packet, index[chosen].int().cpu(), data, limit)
    count = 0
    digest = stats["inner_sha256"]
    if result is not packet:
        count = len(result[2][0])
        sent = chosen[:count]
        paid[sent] = True
        digest, size = _verify(result, metrics, sent)
        assert stats["inner_bytes"] + 22 * count <= size <= limit
    masks = paid.view(len(layers), -1)
    if exchange and count:
        stats.update(incumbent_sha256=digest, incumbent_bytes=size)
        masks = exchange(metrics, factors, weights, masks, stats)
        if stats["swaps"]:
            sent = sent.clone()
            sent[~masks.flatten()[sent]] = (masks.flatten() & ~paid).nonzero().flatten()
            result = (*packet, (index[sent].int().cpu(), signs.pack(torch.cat(errors)[sent])))
            assert torch.equal(sent.sort().values, masks.flatten().nonzero().flatten())
            digest, size = _verify(result, metrics, sent)
            assert size == stats["incumbent_bytes"] and digest != stats["incumbent_sha256"]
    totals = torch.stack([_measure(*args, exchanged=bool(exchange))
                          for args in zip(metrics, weights, masks, strict=True)])
    if not totals.isfinite().all() or not totals[:, -1].all():
        raise ValueError("joint gain disagrees with physical projection")
    fields = ("full_bound", "far_bound", "full_predicted", "far_predicted", "full_gain", "far_gain",
              "full_held", "far_held", "physical_gain")
    stats.update(zip(fields, totals[:, :-1].sum(0).tolist(), strict=True))
    table = torch.cat((torch.stack(counts), masks.sum(1, keepdim=True)), 1).cpu()
    stats.update(zip(("exposed", "shortlisted", "positive", "eligible", "joint_rows"), table.sum(0).tolist(),
                     strict=True))
    stats.update(layer_counts=table.tolist(), wire_sha256=digest, query_bytes=sum(q.nbytes for q in queries),
                 peak_allocated=torch.cuda.max_memory_allocated())
    assert stats["joint_rows"] == count
    return result


def apply(cache, patch):
    if cache[0][0].size(2) < 193:
        raise ValueError("unexpected correction on a short prefix")
    return signs.apply(cache, patch, require_change=True)


def compare(kv, before, after, queries, model, stats, selected, *, student=None):
    """Audit the received rows and compare equal per-layer counts on later WikiText queries."""
    n = kv[0][0].size(2)
    positions = _positions(n, queries[0].device)
    changed, metrics = [], []
    if student is None:
        student = [None] * len(kv)
    for original, base, restored, q, block, counts, probe in zip(
            kv, before, after, queries, model.model.layers, stats["layer_counts"], student, strict=True):
        k, v = original
        key, value = base
        new_key, updated = restored
        assert torch.equal(key, new_key) and torch.equal(value[:, :, :1], updated[:, :, :1])
        assert torch.equal(value[:, :, -64:], updated[:, :, -64:])
        mask = (updated != value)[0, :, 1:-64].any(-1).flatten()
        changed.append(mask)
        weight = block.self_attn.o_proj.weight.float()
        p = _views(k, q, positions)
        a = _views(key, q, positions) if probe is None else _attention(key, probe, positions)
        ids, scores, _, delta, _, _ = _shortlist(v, value, a)
        count = counts[-1]
        assert int(mask.sum()) == count and (scores[:count] > 0).all()
        ids = ids[:count]
        simple = torch.zeros_like(value, dtype=torch.float32)
        simple[0, ids // (n - 65), ids % (n - 65) + 1] = delta[:count]
        actual = updated.float() - value.float()
        target = _read(p, v, weight) - _read(a, value, weight)
        route = _read(p - a, v, weight)
        joint = _read(a, actual, weight)
        other = _read(a, simple, weight)
        diagnostic = [e[:, 64:].double().square().sum((1, 2)) for e in (target, target - joint, target - other)]
        terms = [(2 * e[:, :64].double() * joint[:, :64]).sum((1, 2)) for e in (target, route)]
        fit = (joint[:, :64].double() * (2 * target[:, :64] - joint[:, :64])).sum((1, 2))
        metrics.append(torch.cat((*diagnostic, *terms, fit, mask[ids].sum().view(1))))
    assert torch.cat(changed).nonzero().flatten().tolist() == selected
    total = torch.stack(metrics).sum(0)
    assert total.isfinite().all()
    torch.testing.assert_close(total[10:12], total.new_tensor([stats["full_gain"], stats["far_gain"]]),
                               rtol=5e-5, atol=1e-8)
    fields = ("full_base", "far_base", "full_joint", "far_joint", "full_simple", "far_simple",
              "full_linear", "far_linear", "full_routing", "far_routing", "full_fit", "far_fit", "overlap")
    return dict(zip(fields, total.tolist(), strict=True), rows=len(selected))


def check():
    projected_value.check()
    k = torch.zeros(1, 8, 193, 128, device="cuda", dtype=torch.bfloat16)
    q = k.new_zeros(1, 32, 193, 128)
    positions = _positions(193, q.device)
    assert positions[:64].unique().numel() == 64 and positions[63] < 161 == positions[64]
    p = _views(k, q, torch.tensor([64, 65], device=k.device))
    assert not p[0, :, :, 0, 65:].any() and not p[1, :, :, 0].any()
    assert torch.equal(p[1, :, :, 1, 1], p[0, :, :, 1, 1])
    assert not p[1, :, :, 1, 0].any() and not p[1, :, :, 1, 2:].any()
    assert 0 < p[1, 0, 0, 1].sum() < 1

    # Two redundant writes, an opposing one and a record invisible to the far view.
    x = torch.zeros(2, 4, 4, 3, device=k.device, dtype=torch.float64)
    x[:, 0, 0, 0] = x[:, 1, 2, 0] = x[:, 2, 3, 0] = x[0, 3, 1, 0] = 1
    x[:, 0, 1, 1] = x[:, 1, 3, 1] = .25
    u = x.new_ones(4, 4, 2)
    u[2, 3] = x.new_tensor([-1., .25])
    e = x.new_zeros(2, 3, 2)
    e[:, 0] = x.new_tensor([-.75, 2.])
    b, gram = _terms(x, u, e)
    direct = x.transpose(2, 3) @ u
    flat = direct.flatten(2)
    torch.testing.assert_close(gram, flat @ flat.mT)
    torch.testing.assert_close(b, 2 * (direct * e[:, None]).sum((2, 3)))
    lower, positive = _bounds(b, gram, torch.ones(4, device=k.device, dtype=torch.bool))
    assert positive.tolist() == [True, True, True, False] and gram[0, 2, 0] < 0
    assert (lower[:, 0] > 0).all() and not lower[:, 1].any() and (lower[:, 2] > 0).all()
    for bits in range(16):
        take = torch.tensor([bool(bits & (1 << j)) for j in range(4)], device=k.device)
        take &= lower.amin(0) > 0
        change = direct[:, take].sum(1)
        assert ((change * (2 * e - change)).sum((1, 2)) >= lower[:, take].sum(1)).all()

    v = k.clone()
    k[0, :2, 1, 0] = 2
    v[0, :2, 1] = .25
    v[0, 0, 127] = 1
    weight = torch.zeros(2, 4096, device=k.device)
    weight[0, 0] = weight[0, 512 + 256] = 1
    weight[1, 128] = weight[1, 512 + 384] = 1
    ids, priority, _, counts, metrics = _layer((k, v), (k, k), q, weight, positions)
    assert ids[priority > 0].tolist() == [0, 128] and counts[1] == 2
    assert _measure(metrics, weight, priority > 0)[-1]
    q[:, :, -32:] = 1
    again = _layer((k, v), (k, k), q, weight, positions)
    assert not torch.equal(metrics[2][:, 64:], again[4][2][:, 64:])
    assert torch.equal(priority, again[1])
    assert not _layer((k, v), (k, k), q, weight * 0, positions)[1].any()
