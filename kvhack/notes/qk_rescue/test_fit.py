import pytest
import torch
from fit import bounded_fit


def solve(x):
    return bounded_fit(x.mT @ x, x.sum(1) * x.size(-1), x.size(1))


def test_refit_near_silent_channel_and_negative_unconstrained_estimate():
    g = torch.Generator().manual_seed(52)
    x = torch.rand(3, 2000, 8, generator=g, dtype=torch.double)
    x[:, :, 0] = x[:, :, 1] + 0.01 * x[:, :, 2]
    x[:, :, 7] *= 1e-9
    x = x / (x[:, :, 1:7].sum(-1, keepdim=True) / 8)
    x[:, :, 0] += torch.rand(3, 2000, generator=g) * 0.005
    g, b = x.mT @ x, x.sum(1) * 8
    old = torch.linalg.solve(g, b.unsqueeze(-1)).squeeze(-1)
    assert (old < 0).any()
    u = solve(x).double()
    assert (u > 0).all() and (u <= 32.001 / x.mean(1)).all()
    assert (x @ u.unsqueeze(-1) / 8 - 1).abs().mean() < 0.001


def test_recovers_positive_scalings_and_handles_singular_data():
    x = torch.rand(2, 600, 8, dtype=torch.double)
    u = torch.linspace(0.5, 3, 8)
    x = x / x.mean(-1, keepdim=True) / u
    torch.testing.assert_close(solve(x), u.expand(2, -1), atol=1e-4, rtol=1e-4)
    x[:, :, 2] = 0
    x[:, :, 4] = x[:, :, 5]
    assert (solve(x) > 0).all()
    with pytest.raises(ValueError):
        solve(x * float("nan"))

def test_small_but_informative_channels():
    torch.manual_seed(92)
    u = torch.tensor([1e-2, 0.5, 1, 1.5, 5, 25, 100, 400])
    x = torch.rand(2, 4096, 8, dtype=torch.double)
    x = x / x.mean(-1, keepdim=True) / u
    torch.testing.assert_close(solve(x), u.expand(2, -1), atol=1e-5, rtol=1e-4)
