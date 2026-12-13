"""CPU checks for solutions/cfswap.py: exact one-row add / delete effects and preserved per-head counts."""
import math, os, sys, types

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "solutions"))
import cfswap  # noqa: E402


def _out(q, K, V, keep):
    a = torch.softmax(q @ K[keep].T / math.sqrt(q.shape[1]), -1)
    return a @ V[keep]


def test_exact_add_delete():
    torch.manual_seed(0)
    N, n, d = 37, 60, 16
    q, K, V = torch.randn(N, d, dtype=torch.float64), torch.randn(n, d, dtype=torch.float64) * 1.5, torch.randn(n, d, dtype=torch.float64)
    keep = torch.zeros(n, dtype=torch.bool)
    keep[:4] = True
    keep[torch.randperm(n - 4)[:20] + 4] = True
    Y = _out(q, K, V, torch.ones(n, dtype=torch.bool))
    base = (_out(q, K, V, keep) - Y).pow(2).sum()
    rem = keep.nonzero().squeeze(1)[4:]
    add = (~keep).nonzero().squeeze(1)
    # cap large enough to expose all pairings; recompute every candidate's effect by brute force
    d_ = q.shape[1]
    s = q @ K.T / math.sqrt(d_)
    e = torch.exp(s - s.amax(1, keepdim=True))
    eR = e[:, keep]
    Z = eR.sum(1)
    o = eR @ V[keep] / Z[:, None]
    E = o - Y
    Eo, oo = (E * o).sum(1), (o * o).sum(1)
    ea = e[:, add]
    ben = -cfswap._sse_change(E, o, Eo, oo, V[add], ea / (Z[:, None] + ea))
    er = e[:, rem]
    dam = cfswap._sse_change(E, o, Eo, oo, V[rem], -er / (Z[:, None] - er))
    for c, j in enumerate(add.tolist()):
        k2 = keep.clone(); k2[j] = True
        assert torch.allclose(base - (_out(q, K, V, k2) - Y).pow(2).sum(), ben[c], rtol=1e-8, atol=1e-10)
    for c, i in enumerate(rem.tolist()):
        k2 = keep.clone(); k2[i] = False
        assert torch.allclose((_out(q, K, V, k2) - Y).pow(2).sum() - base, dam[c], rtol=1e-8, atol=1e-10)
    r, a, bs, ds = cfswap.head_swaps(q, K, V, keep, rem, add, 5)
    assert r.numel() == a.numel() <= 5 and bool((bs > ds).all())
    assert bool(keep[r].all()) and not bool(keep[a].any())


class _FakeBase:
    score, unit = "kvzip+gm", "head"

    def __init__(self, S):
        self.S = S

    def _select(self, S, nsink, nbody, ntail):
        body = S[:, :, nsink:].clone()
        body[:, :, nbody - ntail:] = float("inf")
        flat = body.reshape(-1)
        keep = torch.zeros(flat.numel(), dtype=torch.bool)
        keep[flat.argsort(descending=True)[:int(0.15 * flat.numel())]] = True
        return keep.view(S.shape[0], S.shape[1], nbody)

    def compress(self, kv, queries, info):
        n = kv[0][0].shape[2]
        self.ref = _FakeBase._select(self, self.S, 4, n - 4, 6)
        self.got = self._select(self.S, 4, n - 4, 6)
        return None


def test_counts_preserved():
    torch.manual_seed(1)
    L, H, g, n, d = 3, 2, 2, 400, 16
    kv = [(torch.randn(1, H, n, d) * 2, torch.randn(1, H, n, d)) for _ in range(L)]
    S = torch.randn(L, H, n)
    c = cfswap.KVCompressor.__new__(cfswap.KVCompressor)
    c.base = _FakeBase(S)
    c.model = types.SimpleNamespace(model=types.SimpleNamespace(layers=[types.SimpleNamespace(
        self_attn=types.SimpleNamespace(q_proj=types.SimpleNamespace(out_features=H * g * d)))]))
    c._ref_queries = lambda kv_, info_, m: [torch.randn(H * g, m, d) * 2 for _ in range(L)]
    old = cfswap.CAP
    cfswap.CAP = 0.5
    try:
        c.compress(kv, None, {})
    finally:
        cfswap.CAP = old
    ref, got = c.base.ref, c.base.got
    assert torch.equal(ref.sum(-1), got.sum(-1))
    assert torch.equal(ref[:, :, -6:], got[:, :, -6:])
    assert int((ref & ~got).sum()) > 0, "expected some swaps on random data"
    assert "_select" not in vars(c.base)


if __name__ == "__main__":
    test_exact_add_delete()
    test_counts_preserved()
    print("ok")
