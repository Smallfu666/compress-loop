import torch
from solutions.v10 import KVCompressor


def _case(seed=0, L=2, H=3, n=2000, ntail=8, keep=0.3):
    g = torch.Generator().manual_seed(seed)
    Z = torch.randn(L, H, n, generator=g)
    N = torch.randn(L, H, n, generator=g)
    flat = Z.clone(); flat[:, :, n - ntail:] = float("inf")
    m = int(keep * flat.numel())
    mask = torch.zeros(flat.numel(), dtype=torch.bool); mask[flat.reshape(-1).argsort(descending=True)[:m]] = True
    return mask.view(L, H, n), Z, N, ntail


def test_counts_tail_and_core_preserved():
    mask, Z, N, ntail = _case()
    out, sw, free = KVCompressor._contrast(None, mask, Z, N, ntail, w=0.25)
    assert torch.equal(out.sum(-1), mask.sum(-1))
    assert torch.equal(out[:, :, -ntail:], mask[:, :, -ntail:])
    nfree = mask.shape[-1] - ntail
    for l in range(mask.shape[0]):
        for h in range(mask.shape[1]):
            kept = mask[l, h, :nfree].nonzero().squeeze(1)
            b = min(kept.numel() // 10, nfree - kept.numel())
            core = kept[Z[l, h, kept].argsort(descending=True)[:kept.numel() - b]]
            assert out[l, h, core].all()
    assert 0 < sw <= free // 10 + mask.shape[0] * mask.shape[1]


def test_zero_weight_and_constant_probe_reproduce_mask():
    mask, Z, N, ntail = _case(1)
    out, sw, _ = KVCompressor._contrast(None, mask, Z, N, ntail, w=0.0)
    assert torch.equal(out, mask) and sw == 0
    out, sw, _ = KVCompressor._contrast(None, mask, Z, torch.zeros_like(N), ntail, w=0.25)
    assert torch.equal(out, mask) and sw == 0
