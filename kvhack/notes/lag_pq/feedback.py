import torch

from notes.lag_pq import entropy
from solutions.latent_residual import _pack, _rotate, _unpack


def residuals(frozen, caches, blocks, rotation):
    source, decoded = caches
    systems = []
    offset = 0
    for i, (_, sk, u, _, sv, _, pred) in enumerate(blocks):
        if pred is not None:
            k = frozen.features(source, i, 0, rotation) - frozen.features(decoded, i, 0, rotation)
            v = frozen.features(source, i, 1, rotation) - frozen.features(decoded, i, 1, rotation)
            grad = (k / sk) @ u.T + (v / sv) @ pred.T
            gram = u @ u.T + pred @ pred.T
            systems.append((offset, grad, gram))
        offset += len(u)
    if not systems or offset != 2048:
        raise ValueError("expected K-conditioned V predictor")
    return systems


def _edits(grad, gram, step, limit):
    change = grad.sign() * step
    benefit = 2 * grad * change - change.square() * gram.diagonal()
    values, index = benefit.topk(limit, dim=1)
    keep = torch.zeros_like(benefit, dtype=torch.bool).scatter_(1, index, values > 0)
    move = change * keep
    gain = (move * (2 * grad - move @ gram)).sum(1)
    if not torch.isfinite(gain).all():
        raise ValueError("nonfinite joint residual gain")
    return (move.sign() * (gain > 0)[:, None]).int(), gain.clamp_min(0)


def refine(data, groups, systems, plan):
    ids, (scale, weights, packet, delta) = data
    m = len(ids)
    original = _unpack(packet, m, 2048, "cuda").int()
    step = delta / weights.cuda().float()
    for _, grad, _ in systems:
        _rotate(grad, plan)
    old = entropy.size(packet)
    for limit in (16, 4, 1):
        edits = torch.zeros_like(original)
        predicted = 0.
        for start, grad, gram in systems:
            cols = slice(start, start + len(gram))
            edit, gain = _edits(grad, gram, step[cols], limit)
            edits[:, cols] = edit
            predicted += float(gain.sum())
        count = int(edits.abs().sum())
        symbols = original + edits
        if not count or symbols.abs().amax() > 32767:
            continue
        revised = _pack(symbols)
        extra = entropy.size(revised) - old
        if extra > (groups - m) * 12:
            continue
        remaining = min(4 * m, (24 * groups - extra) // 24)
        assert m <= remaining and 24 * remaining + extra <= 24 * groups
        updated = ids, (scale, weights, revised, delta)
        return updated, remaining, dict(edits=count, extra_bytes=extra, proxy_gain=predicted)
    return data, groups, dict(edits=0, extra_bytes=0, proxy_gain=0.)


def check():
    device = "cuda"
    u = torch.randn(9, 16, device=device)
    p = torch.randn(9, 16, device=device)
    k, v = torch.randn(2, 17, 16, device=device)
    step = torch.linspace(.05, .4, 9, device=device)
    gram = u @ u.T + p @ p.T
    grad = k @ u.T + v @ p.T
    edits, gain = _edits(grad, gram, step, 4)
    move = edits * step
    before = k.square().sum(1) + v.square().sum(1)
    after = (k - move @ u).square().sum(1) + (v - move @ p).square().sum(1)
    assert gain.sum() > 0 and (edits.abs().sum(1) <= 4).all()
    torch.testing.assert_close(before - after, gain, rtol=1e-4, atol=2e-5)
    zero, gain = _edits(grad * 0, gram, step, 4)
    assert not zero.any() and not gain.any()
