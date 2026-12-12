import pytest
import torch
from coverage_probe import allocate, attention, prior


def test_marginal_coverage():
    # The first query already has 0.6 retained. The second query is uncovered.
    p = torch.tensor([[.6, .4, 0], [0, 0, .25]])
    mask = torch.tensor([True, False, False])
    assert allocate(p, mask, 2).tolist() == [True, False, True]
    assert torch.equal(allocate(p, mask, 1), mask)
    assert allocate(p, mask, 3).all()
    with pytest.raises(ValueError):
        allocate(p, mask, 0)


def test_replay_mass_matches_p15():
    g = torch.Generator().manual_seed(220)
    q, k, local = (torch.randn(*s, generator=g) for s in [(2, 16, 32), (227, 32), (16, 32)])
    ref, _ = prior.c.score_segment(q, k, k, local, local)
    p = attention(q, k, local)
    assert torch.equal(p.sum(0), ref)
    mandatory = torch.arange(227) < 4
    selected = allocate(p, mandatory, 23)
    assert selected[mandatory].all() and selected.sum() == 23
