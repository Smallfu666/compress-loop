import copy

import torch

from notes.lag_pq import joint_selection
from notes.lag_pq.joint_selection import apply as apply


def encode(parent, encoder, kv, tail, info):
    local = copy.copy(encoder)
    cached = None

    def symbols(archive):
        nonlocal cached
        n, step, _, data = archive
        if cached is None:
            cached = n, step, data, encoder.symbols(archive)
        else:
            assert (n, step) == cached[:2] and data is cached[2]
        return cached[3]

    local.symbols = symbols
    body = parent.compress(local, kv, tail, info)
    decoded = parent.decompress(local, body)
    if info.get("check_symbols"):
        fresh = parent.decompress(encoder, body)
        assert all(torch.equal(x, y) for a, b in zip(decoded, fresh, strict=True)
                   for x, y in zip(a, b, strict=True))
        local.last_stats["uncached_match"] = True
    encoder.last_stats = local.last_stats
    return body, decoded


def _gain(z, b, gram):
    return (z * (b - z @ gram)).sum(-1)


def _search(path, b, gram, paid, pool):
    old = paid.double()
    local = b - 2 * (gram @ old)
    scale = _gain(old, b, gram).clamp_min(1e-12)
    terms = torch.stack((path, local))
    direction = 1 - 2 * old
    single = (terms * direction - gram.diagonal(dim1=1, dim2=2)) / scale[:, None]
    score = single.amin(1)
    k = torch.arange(33, device=paid.device)
    eligible = pool & ~paid
    valid = k <= torch.minimum(paid.sum(), eligible.sum())

    def prefixes(mask):
        rank = score.masked_fill(~mask, -torch.inf).argsort(dim=1, descending=True, stable=True).argsort(1)
        return rank[:, None] < k[:, None]

    z = prefixes(eligible).double() - prefixes(paid).double()
    z = z[:, None]
    cost = z @ gram
    gains = (z * (terms[:, :, None] - cost)).sum(-1)
    local_gain = (z * (local[:, None] - cost)).sum(-1)
    ok = valid & (local_gain >= -.01 * scale[:, None]).all(1)
    utility = (gains / scale[:, None]).amin(1)
    best = utility.masked_fill(~ok | (utility <= 1e-5), 0).argmax(1)
    pick = k == best[:, None]
    masks = paid ^ (z[:, 0].bool() & pick[..., None]).any(1)
    predicted = (gains[0] * pick[0]).sum(1)
    isolated = (local_gain[0] * pick[0]).sum(1)
    return masks, predicted, isolated


def _write(layer, weight, mask):
    x, rows = layer[:2]
    read = torch.einsum("varq,ahd->vqhrd", x, rows.masked_fill(~mask[:, None, None], 0))
    return read.flatten(2) @ weight.float().T


def _prefix(errors, triangle):
    return (triangle @ errors.flatten(1)).view_as(errors)


def _loss(errors):
    energy = errors.square().sum((0, 3))
    return torch.stack((energy[:, :64].sum(1), energy[:, 64:].sum(1)))


def _exchange(layers, factors, weights, paid, stats):
    n = len(layers)
    triangle = torch.ones(n, n, dtype=torch.float64, device=paid.device).tril()
    original = torch.stack([layer[2].double() - _write(layer, w, mask).double()
                            for layer, w, mask in zip(layers, weights, paid, strict=True)])
    initial = _prefix(original, triangle)
    tail = _prefix(initial[:, :, :64], triangle.T)
    earlier = torch.zeros_like(tail[0])
    decisions, predictions, isolated, errors = [], [], [], []
    for i, (layer, (u, pool), w, mask) in enumerate(zip(layers, factors, weights, paid, strict=True)):
        x, _, residual, b, gram = layer[:5]
        depth = n - i
        target = (tail[i] / depth - earlier).float()
        linear = 2 * ((x[..., :64].flatten(1, 2) @ target) * u.flatten(0, 1))
        path = linear.view(2, len(mask), -1).sum(2, dtype=torch.float64)
        pair, predicted, local = _search(path, b, gram, mask, pool)
        current = torch.stack([residual.double() - _write(layer, w, m).double() for m in pair])
        earlier += original[i, :, :64] - current[0, :, :64]
        decisions.append(pair)
        predictions.append(predicted * depth)
        isolated.append(local * depth)
        errors.append(current)

    chosen, control = torch.stack(decisions, 1)
    new, comparison = torch.stack(errors, 1)
    pools = torch.stack([p for _, p in factors])
    assert not ((chosen | control | paid) & ~pools).any()
    assert torch.equal(chosen.sum(1), paid.sum(1)) and torch.equal(control.sum(1), paid.sum(1))
    changed = chosen ^ paid
    changes = torch.stack([(layer[1] != 0).sum((1, 2)) for layer in layers])
    assert (changes[changed | paid] > 0).all()
    swaps = (chosen & ~paid).sum(1)
    local_swaps = (control & ~paid).sum(1)
    different = (chosen & ~control).sum(1)
    predicted = torch.stack(predictions).sum(0)
    base = _loss(initial)
    final = _loss(_prefix(new, triangle))
    local = _loss(_prefix(comparison, triangle))
    reduction = base[0] - final[0]
    truth = torch.stack([layer[2] for layer in layers])[:, :, :64].double().square().sum((2, 3))
    before = truth - original[:, :, :64].square().sum((2, 3))
    after = truth - new[:, :, :64].square().sum((2, 3))
    assert (after >= .99 * before - 1e-9).all()
    values = torch.stack((*base, *final, *local, predicted, torch.stack(isolated).sum(0)))
    assert values.isfinite().all() and (reduction > 0).all() == changed.any()
    assert ((predicted - reduction).abs() <= 5e-6 * base[0] + 1e-10).all()
    stats.update(swaps=int(swaps.sum()), vs_local=int(different.sum()), local_swaps=int(local_swaps.sum()),
                 changed_v=int(changes[changed].sum()), vs_inner=int(changes[chosen].sum()),
                 exchanges=torch.stack((swaps, local_swaps, different), 1).tolist())
    for name, fields in zip(("full", "far"), values.T.tolist(), strict=True):
        for key, value in zip(("start", "start_held", "end", "end_held", "control", "control_held",
                               "path_gain", "isolated_gain"), fields, strict=True):
            stats[name + "_" + key] = value
    return chosen


def repair(kv, decoded, queries, packet, limit, stats, model):
    stats.update(swaps=0, changed_v=0, vs_inner=0, local_swaps=0, vs_local=0)
    return joint_selection.repair(kv, decoded, queries, packet, limit, stats, model, exchange=_exchange)


def verify(capture, decoder, stats):
    base = decoder.decompress(capture.packet[:2])
    counts, masks = [], []
    for (k, v), (key, value) in zip(base, capture.restored, strict=True):
        assert torch.equal(k, key)
        diff = (v != value)[0]
        assert not diff[:, :1].any() and not diff[:, -64:].any()
        counts.append(diff.sum())
        masks.append(diff[:, 1:-64].any(-1).flatten())
    assert int(torch.stack(counts).sum()) == stats["vs_inner"]
    assert torch.cat(masks).nonzero().flatten().tolist() == sorted(capture.packet[2][0].tolist())


def check():
    joint_selection.check()
    r = torch.tensor([1., -1.], device="cuda", dtype=torch.float64)
    tri = r.new_ones(2, 2).tril()
    assert ((tri @ r).square().sum(), (tri @ (r - r.new_tensor([1.5, 0.]))).square().sum()) == (1., 2.5)
    u = r.new_tensor([[1., 0.], [0., 1.], [1.5, 0.], [0., 1.5]])
    gram = (u @ u.T).expand(2, -1, -1)
    paid = torch.tensor([True, True, False, False], device=r.device)
    pool = torch.ones_like(paid)
    b = (4 * u.sum(1)).expand(2, -1)
    pair, gain, isolated = _search(b, b, gram, paid, pool)
    assert torch.equal(pair, (~paid).expand_as(pair))
    assert gain.tolist() == [3.5, 3.5] and isolated.tolist() == [1.5, 1.5]
    for z in ([-1, 0, 1, 0], [-1, -1, 1, 1]):
        delta = r.new_tensor(z)
        update = delta @ u
        assert (_gain(delta, b - 2 * (gram @ paid.double()), gram) == (2 * update - update.square()).sum()).all()
    for mask in (paid, ~pool, pool):
        result = _search(b, b, gram, mask, mask)[0]
        assert torch.equal(result, mask.expand_as(result))
    opposite = b.clone()
    opposite[1] = 0
    assert torch.equal(_search(opposite, b, gram, paid, pool)[0][0], paid)
    equal = u[:2].repeat(2, 1)
    tied = (equal @ equal.T).expand_as(gram)
    assert torch.equal(_search(b[:, :2].repeat(1, 2), b[:, :2].repeat(1, 2), tied, paid, pool)[0][0], paid)
    x = r.new_ones(2, 2, 1, 96).float()
    rows = x.new_tensor([1., 1.5]).view(2, 1, 1)
    layers = []
    for value in (1.25, 1.625, 1.375):
        target = x.new_full((2, 96, 1), value)
        target[:, 64:] = -10
        linear = 128 * value * rows.flatten().double().expand(2, -1)
        g = 64 * torch.outer(rows.flatten(), rows.flatten()).double().expand(2, -1, -1)
        layers.append((x, rows, target, linear, g))
    for second, take, gain in ((layers[1], True, 48), (layers[2], False, 24)):
        stats = {}
        choice = _exchange([layers[0], second], [(rows, pool[:2])] * 2, [x.new_ones(1, 1)] * 2,
                           paid[::2].repeat(2, 1), stats)
        assert choice.tolist() == [[False, True], [not take, take]]
        assert stats["vs_local"] == (1 if take else 2)
        for view in ("full", "far"):
            assert stats[view + "_path_gain"] == gain
            assert stats[view + "_start"] - stats[view + "_end"] == gain
