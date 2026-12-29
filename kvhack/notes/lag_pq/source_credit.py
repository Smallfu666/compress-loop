"""Measure direct source access in one extra, teacher-only replay."""

import torch

from notes.lag_pq import distill, recall


def paired(ids, n, ablate=True):
    history = n - 64
    positions = torch.arange(64, device=ids.device)
    start = positions // 8 * 8
    mask = torch.ones((128, history + 128), device=ids.device, dtype=torch.bool)
    mask[:64, history:] = torch.arange(128, device=ids.device) <= positions[:, None]
    mask[64:, history:history + 64] = positions < start[:, None]
    mask[64:, history + 64:] = (positions >= start[:, None]) & (positions <= positions[:, None])
    if ablate:
        source = recall._probes(torch.arange(n, device=ids.device)[None])[0].view(8, 8)
        mask[64:].scatter_(1, source[positions // 8], False)
    return ids.repeat(1, 2), (history + positions).repeat(1, 2), mask[None, None]


def weights(clean, shadow):
    if not torch.isfinite(clean).all() or not torch.isfinite(shadow).all():
        raise ValueError("nonfinite source probability")
    return 1 + (clean - shadow).clamp_min(0)


@torch.no_grad()
def measure(model, kv, ids, teacher, stats):
    seq, pos, mask = paired(ids, kv[0][0].size(2))
    logits, _ = distill._log_probs(model, kv, seq, position_ids=pos, attention_mask=mask)
    clean, shadow = (recall._read(part, ids).exp() for part in logits.chunk(2, 1))
    w = weights(clean, shadow)
    stats.update(source_weights=w.flatten().tolist(), source_active=int((w > 1).sum()),
                 source_gap=float((clean - shadow).abs().mean()),
                 ordinary_gap=float((clean - teacher.exp()).abs().max()))
    return w


def loss(teacher, student, w):
    return (w * (teacher - student).clamp_min(0).square()).mean()


def check(model, kv, ids):
    for n in (193, 277):
        h = n - 64
        seq, pos, mask = paired(ids, n)
        assert pos.tolist() == [list(range(h, n)) * 2] and torch.equal(seq, torch.cat((ids, ids), 1))
        assert mask.shape == (1, 1, 128, h + 128) and mask.dtype == torch.bool
        for i, row in enumerate(mask[0, 0].tolist()):
            expected = set(range(h + i + 1))
            if i >= 64:
                block = (i - 64) // 8
                source = 1 + 2 * block * (n - 65) // 16
                expected = set(range(h + 8 * block)) - set(range(source, source + 8))
                expected.update(range(n + 8 * block, h + i + 1))
            assert {j for j, visible in enumerate(row) if visible} == expected

    p = torch.tensor([.02, .75, .25], device=ids.device)
    assert torch.equal(weights(p, p), torch.ones_like(p))
    torch.testing.assert_close(weights(p, p.new_tensor([.0001, 0., .5])), p.new_tensor([1.0199, 1.75, 1.]))
    with torch.enable_grad():
        x = p.new_zeros((), requires_grad=True)
        s = torch.stack((x, -1.5 * x))
        t = torch.ones_like(s)
        ordinary, = torch.autograd.grad(recall._loss(t, s), x, retain_graph=True)
        uniform, = torch.autograd.grad(loss(t, s, t), x, retain_graph=True)
        weighted, = torch.autograd.grad(loss(t, s, p.new_tensor([2., 1.])), x)
        assert ordinary == uniform == .5 and weighted == -.5

    n = kv[0][0].size(2)
    seq, pos, mask = paired(ids, n)

    def run(tokens, attention):
        return distill._log_probs(model, kv, tokens, position_ids=pos, attention_mask=attention)[0]

    original = run(seq, mask)
    changed = seq.clone()
    changed[0, 64] = (changed[0, 64] + 1) % model.config.vocab_size
    other = run(changed, mask)
    assert torch.equal(original[:, :64], other[:, :64]) and torch.equal(original[:, 72:], other[:, 72:])
    assert not torch.equal(original[:, 64], other[:, 64])
    clean, shadow = (recall._read(part, ids).exp() for part in original.chunk(2, 1))
    ordinary = recall._read(distill._log_probs(model, kv, ids)[0], ids).exp()
    twin = run(seq, paired(ids, n, ablate=False)[2])
    left, right = (recall._read(part, ids).exp() for part in twin.chunk(2, 1))
    assert torch.equal(clean, left)
    gap = (left - right).abs()
    effect = (clean - shadow).abs()
    assert torch.isfinite(torch.stack((gap, effect, ordinary))).all()
    return dict(twin_max=float(gap.max()), twin_mean=float(gap.mean()),
                ordinary_max=float((clean - ordinary).abs().max()), ordinary_mean=float((clean - ordinary).abs().mean()),
                ablated_max=float(effect.max()), ablated_mean=float(effect.mean()))
