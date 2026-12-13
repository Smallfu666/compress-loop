"""CPU checks for S1."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "p11"))
import s1  # noqa: E402
from test_p11 import tiny  # noqa: E402,F401 (fixture)


def test_rope_round_trip_and_capture_match(tiny):
    model, tok = tiny
    prefix, _ = s1.p11.document(2, records=8, lookups=1)
    pre, _, P = s1.p11.forward(model, tok, prefix, [])
    cos, sin = s1.rope_tables(model, P)
    K = pre[0][1]
    assert torch.allclose(s1.rerope(s1.derope(K, cos, sin), cos, sin), K, atol=1e-5)


def test_features_are_causal_window():
    table = torch.arange(10.0)[:, None].repeat(1, 2)
    X = s1.features(table, torch.tensor([3, 5, 7]))
    assert X.shape == (3, 2 * s1.WINDOW_TOKENS + 1)
    assert X[0].tolist() == [3, 3, 0, 0, 0, 0, 0, 0, 1] and X[2, :6].tolist() == [7, 7, 5, 5, 3, 3]


def test_exact_fill_is_lossless_and_runs(tiny):
    model, tok = tiny
    res, _ = s1.run(model, tok, [7], [8], ranks=(16,), lookups=5, records=30)
    r = res[0]
    assert r["sse"]["full"] == [0.0, 0.0] and r["sse"]["A"][0] > 0
    assert all(v == v for k in r["sse"] for v in r["sse"][k])
