"""CPU checks for S2."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "p11"))
import s2  # noqa: E402
from test_p11 import tiny  # noqa: E402,F401 (fixture)


def test_merge_keeps_norms_and_is_exact_for_parallel_rows():
    a = torch.randn(3, 5, 8)
    a2, b2 = s2.merge(a, 2.5 * a)
    assert torch.allclose(a2, a, atol=1e-5) and torch.allclose(b2, 2.5 * a, atol=1e-5)
    b = torch.randn(3, 5, 8)
    a3, b3 = s2.merge(a, b)
    assert torch.allclose(a3.norm(dim=-1), a.norm(dim=-1), atol=1e-5)
    assert torch.allclose(a3 / a3.norm(dim=-1, keepdim=True), b3 / b3.norm(dim=-1, keepdim=True), atol=1e-5)


def test_equal_bytes():
    L, keep = 28, 0.10
    km = s2.equal_keep(L, keep, len(s2.pairs(L)))
    rows = km * (L - 14) + km * 7 * (1 + s2.NORM_BYTES / s2.p11.ROW_BYTES)
    assert abs(rows - keep * L) < 1e-9 and km > keep
    assert s2.pairs(28) == [(14, 15), (16, 17), (18, 19), (20, 21), (22, 23), (24, 25), (26, 27)]


def test_mass_selection_matches_p11(tiny):
    model, tok = tiny
    prefix, _ = s2.p11.document(3, records=10, lookups=1)
    pre, _, P = s2.p11.forward(model, tok, prefix, [])
    Q, K, _ = pre[0]
    assert torch.equal(s2.top(s2.mass(Q, K, P), 0.2, P), s2.p11.select(Q, K, P, 0.2))


def test_runs(tiny):
    model, tok = tiny
    r = s2.run(model, tok, [5], lookups=4, records=20, pair_list=[(0, 1)])[0]
    assert all(v[0] >= 0 and v[0] == v[0] for v in r["sse"].values())
    assert len(r["cos"]) == 1 and r["keep_M"] > 0.10
