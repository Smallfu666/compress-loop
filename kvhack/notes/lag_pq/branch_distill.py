import math

import torch

from notes.lag_pq import distill


def forks(teacher, student, limit):
    rows = torch.arange(64, device=teacher.device).view(8, 8)[:, 3:7]
    top = teacher[0, rows].topk(2, dim=-1)
    choice = student[0, rows].argmax(-1)
    valid = (top.values[..., 0] > top.values[..., 1]) & (top.indices[..., 0] != choice) & (choice < limit)
    span = valid.any(-1).nonzero().flatten()
    first = valid.long().argmax(-1)[span]
    return rows[span, first], choice[span, first]


def tree(ids, history, at, tokens):
    main = torch.arange(64, device=ids.device)
    positions = torch.cat((main, at + 1))
    size = positions.numel()
    mask = torch.ones(size, history + size, dtype=torch.bool, device=ids.device)
    mask[:, history:history + 64] = main <= torch.cat((main, at))[:, None]
    mask[:, history + 64:] = False
    mask[64:, history + 64:].fill_diagonal_(True)
    return torch.cat((ids, tokens[None]), 1), history + positions[None], mask[None, None]


def divergence(target, actual, at, tokens):
    keep = actual[0, at].detach().argmax(-1) == tokens
    indices = torch.cat((at, torch.arange(64, actual.size(1), device=at.device)))
    p = target[0, indices]
    kl = (p.exp() * (p - actual[0, indices])).sum(-1)
    fork, leaf = kl.chunk(2)
    return (fork + keep * leaf).mean(), int(keep.sum())


def gradient(clean, extra, point, stats):
    if not torch.isfinite(torch.stack((clean, extra))).all():
        raise ValueError("nonfinite branch loss")
    weight = stats["fork_weight"]
    if weight:
        return torch.autograd.grad(clean + weight * extra, point)[0]
    g, = torch.autograd.grad(clean, point, retain_graph=True)
    f, = torch.autograd.grad(extra, point)
    a, b = float(g.abs().sum()), float(f.abs().sum())
    if not math.isfinite(a + b):
        raise ValueError("nonfinite branch gradients")
    if not a or not b:
        return None
    weight = a / (4 * b)
    grad = g + weight * f
    descent = float((g * grad.sign()).sum()) / a
    if not math.isfinite(descent) or descent < .5 - 1e-5:
        raise ValueError("lost initial copy descent")
    stats.update(fork_weight=weight, fork_descent=descent)
    return grad


def check(model, kv, ids):
    original = torch.zeros(1, 64, 4, device=ids.device)
    changed = original.clone()
    original[0, [3, 4, 11, 62], 0] = 1
    changed[0, [3, 4, 12, 62], 1] = 1
    changed[0, 11, 3] = 1
    at, tokens = forks(original, changed, 3)
    assert at.tolist() == [3, 62] and tokens.tolist() == [1, 1]
    assert not forks(original, original, 3)[0].numel()
    history = kv[0][0].size(2) - 64
    seq, pos, mask = tree(ids, history, at, tokens)
    assert pos[0].tolist() == list(range(history, history + 64)) + [history + 4, history + 63]
    assert mask.shape == (1, 1, 66, history + 66) and mask[..., :history].all()
    for i, row in enumerate(mask[0, 0, :, history:].tolist()):
        end = i if i < 64 else int(at[i - 64])
        assert [j for j, seen in enumerate(row) if seen] == list(range(end + 1)) + ([i] if i >= 64 else [])

    def logits(x):
        return distill._logits(model, kv, x, position_ids=pos, attention_mask=mask)[0]

    base = logits(seq)
    assert base.size(1) == 66 and torch.isfinite(base).all()
    trial = seq.clone()
    trial[0, 64] += 1
    alt = logits(trial)
    assert torch.equal(alt[:, :64], base[:, :64]) and torch.equal(alt[:, 65], base[:, 65])
    assert not torch.equal(alt[:, 64], base[:, 64])
    trial = seq.clone()
    trial[0, 4] = (trial[0, 4] + 1) % model.config.vocab_size
    assert torch.equal(logits(trial)[:, 64], base[:, 64])

    p = original.new_tensor([.5, .3, .2]).log().expand(1, 66, -1)
    q = p.clone()
    q[0, at] = p[0, at][:, [1, 0, 2]]
    loss, count = divergence(p, q, at, tokens)
    assert count == 2 and abs(float(loss) - .2 * math.log(5 / 3)) < 1e-6
    q[0, 64:] = q[0, at]
    assert torch.allclose(divergence(p, q, at, tokens)[0], 2 * loss)
    q[0, at] = p[0, at]
    assert divergence(p, q, at, tokens) == (0., 0)
    with torch.enable_grad():
        x = original.new_tensor([1., 1.], requires_grad=True)
        stats = {"fork_weight": 0.}
        assert gradient(x.sum(), x.sum() * 0, x, stats) is None
        grad = gradient(x.sum(), -x[0] * 2, x, stats)
        assert stats["fork_weight"] == .25 and torch.equal(grad, x.new_tensor([.5, 1.]))
