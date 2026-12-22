import torch


def _gain(q, weights, values, target, dk, dv):
    output = weights @ values
    error = target - output
    shift = q @ dk.T
    decay = (-shift.abs()).exp()
    change = weights * (-shift.abs()).expm1()
    scaled = torch.where(shift > 0, weights, weights * decay)
    denominator = scaled + torch.where(shift > 0, (1 - weights) * decay, 1 - weights)
    interior = (weights > 0) & (weights < 1)
    alpha = torch.where(interior, torch.where(shift > 0, -change, change) / denominator, 0.)
    beta = torch.where(interior, scaled / denominator, weights)
    error_v = error @ values.T - (error * output).sum(1, keepdim=True)
    spread = values.square().sum(1) + output.square().sum(1, keepdim=True) - 2 * (output @ values.T)
    cross = (values * dv).sum(1) - output @ dv.T
    dot = alpha * error_v + beta * (error @ dv.T)
    norm = alpha.square() * spread + beta.square() * dv.square().sum(1) + 2 * alpha * beta * cross
    return (2 * dot - norm).sum(0)


def _heads(side):
    heads = {}
    start = 0
    for idx, mu, _, synthesis in side:
        entries = heads.setdefault((idx // 16, idx % 8), {})
        kind = (idx // 8) % 2
        if kind in entries:
            raise ValueError("duplicate side projection")
        entries[kind] = start, mu, synthesis
        start += synthesis.size(0)
    if start != 384:
        raise ValueError("expected 384 side coordinates")
    return heads


def _updates(pair, entries, z, rotation):
    rope, cos, sin = rotation
    streams = [tensor.float().clone() for tensor in pair]
    changes = {}
    for kind, (offset, mu, synthesis) in entries.items():
        raw = pair[kind][1:].float()

        def restore(delta):
            if kind == 0:
                delta = rope(delta[:, None], cos[1:len(raw)+1], sin[1:len(raw)+1])[:, 0]
            return (raw + delta).to(pair[kind].dtype).float()

        baseline = restore(mu.expand_as(raw))
        streams[kind][1:] = baseline
        end = offset + len(synthesis)
        for group in range(offset // 96, (end - 1) // 96 + 1):
            lo, hi = max(offset, group * 96), min(end, (group + 1) * 96)
            delta = z[:len(raw), lo:hi] @ synthesis[lo-offset:hi-offset]
            update = restore(delta + mu) - baseline
            changes.setdefault(group, {})[kind] = torch.cat((torch.zeros_like(raw[:1]), update))
    return streams, changes


def scores(cache, side, z, rotation):
    truth, decoded, queries = cache
    stop = len(z) + 1 - 64
    benefit = z.new_zeros(len(z), 4)
    if stop < 2:
        return benefit
    for (layer, head), entries in _heads(side).items():
        q = queries[layer][0, 4*head:4*head+4, -64:-16:4].reshape(-1, 128).float() * (128 ** -.5)
        true_k, true_v = (part[0, head, :stop].float() for part in truth[layer])
        target = (q @ true_k.T).softmax(-1) @ true_v
        pair = [part[0, head, :stop] for part in decoded[layer]]
        (k, v), changes = _updates(pair, entries, z, rotation)
        weights = (q @ k.T).softmax(-1)
        zero = torch.zeros_like(k)
        for group, change in changes.items():
            delta = _gain(q, weights, v, target, change.get(0, zero), change.get(1, zero))
            benefit[:stop-1, group] += delta[1:]
    if not torch.isfinite(benefit).all():
        raise ValueError("nonfinite attention benefit")
    return benefit


def blend(prior, benefit, fraction):
    if prior.shape != benefit.shape or not 0 <= fraction < 1:
        raise ValueError("invalid output gain dimensions or weight")
    scale = prior.abs().sum() / benefit.abs().sum().clamp_min(1e-12)
    return (1 - fraction) * prior + fraction * scale * benefit


def measure(truth, decoded, queries):
    stop = truth[0][0].size(2) - 64
    loss = torch.zeros(64, device=truth[0][0].device)
    norm = torch.zeros_like(loss)
    for exact, approx, query in zip(truth, decoded, queries, strict=True):
        q = query[0, :, -64:].reshape(8, -1, 128).float() * (128 ** -.5)

        def read(pair):
            k, v = (part[0, :, :stop].float() for part in pair)
            return (q @ k.mT).softmax(-1) @ v

        target = read(exact)
        loss += (target - read(approx)).square().view(-1, 64, 128).sum((0, 2))
        norm += target.square().view(-1, 64, 128).sum((0, 2))
    return {name: float(loss[sl].sum() / norm[sl].sum().clamp_min(1e-12))
            for name, sl in (("fit_nmse", slice(0, 48, 4)), ("last16_nmse", slice(48, 64)))}


def check():
    prior = torch.tensor([[1., 2.]], device="cuda")
    benefit = torch.tensor([[2., -1.]], device="cuda")
    assert torch.equal(blend(prior, benefit, .5), 0.5 * (prior + benefit))
    torch.testing.assert_close(blend(prior, benefit * 1e3, .5), blend(prior, benefit, .5))
    q, target = torch.randn(2, 7, 8, device="cuda")
    k, v, dk, dv = torch.randn(4, 5, 8, device="cuda")
    q = q / 8 ** .5
    weights = (q @ k.T).softmax(-1)
    original = (target - weights @ v).square().sum()
    for key, value in ((dk, dv), (dk, dv * 0), (dk * 0, dv), (dk * 150, dv)):
        predicted = _gain(q, weights, v, target, key, value)
        direct = []
        for j in range(len(k)):
            a, b = k.clone(), v.clone()
            a[j] += key[j]
            b[j] += value[j]
            actual = (q @ a.T).softmax(-1) @ b
            direct.append(original - (target - actual).square().sum())
        torch.testing.assert_close(predicted, torch.stack(direct), atol=5e-5, rtol=1e-4)
