import torch
import tiers


def test_wire():
    g = torch.Generator().manual_seed(117)
    n = 1125
    k, v = (torch.randn(3, n, 32, generator=g) for _ in range(2))
    score = torch.rand(3, n, generator=g)
    mask = torch.stack([tiers.p.prior.c.choose(s, 113) for s in score])
    pre, plan = {0:(None, k, v)}, {0:dict(keep=mask, score=score)}
    ref = tiers.p.scope.pack_all(pre, plan)
    flat = tiers.save(pre, plan, "flat", 71)
    assert len(ref) == len(flat)
    _, [a] = tiers.p.scope.unpack(ref)
    _, [b] = tiers.restore(flat)
    assert all(torch.equal(u, w) for u, w in zip(a, b))
    for mode in ("replay", "random"):
        blob = tiers.save(pre, plan, mode, 71)
        length, [c] = tiers.restore(blob)
        assert length == n and len(blob) > 0
        for x, y in zip(b, c):
            assert x.shape == y.shape and torch.equal(x[:, :, :4], y[:, :, :4])
            assert torch.equal(x[:, :, -64:], y[:, :, -64:]) and not torch.equal(x, y)


def test_tier_cardinality():
    index = torch.arange(4, 128)[None]
    score = index.new_ones((1, 128)).float()
    score[:, 4:16] = 2.
    flag = tiers.tiers(index, score, 128)
    m = tiers.multiplier(flag, index, 128).flatten()
    assert (m[:12] == .70).all() and (m[12:60] == 1.125).all() and (m[60:] == 1.).all()
