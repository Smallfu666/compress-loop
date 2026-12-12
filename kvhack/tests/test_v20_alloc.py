"""CPU checks for the P04 per-head allocation diagnostic. No pretrained weights or data."""
import torch

from test_v20 import observe
from test_v20_swap import _refs, _synthetic
from solutions import v20


def test_column_bits_matches_counting():
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(-5, 9, (300, 7), generator=g).float()
    live = torch.tensor([1, 1, 0, 1, 0, 1, 1], dtype=torch.bool)
    want = 0.0
    for c in range(7):
        if live[c]:
            _, counts = codes[:, c].unique(return_counts=True)
            p = counts / 300
            want -= float((p * p.log2()).sum())
    assert abs(v20._column_bits(codes, live) - want) < 1e-4


def test_alloc_budget_and_held_out(tmp_path, monkeypatch):
    mod, kv, hidden, _, _ = _synthetic(tmp_path, 0)
    enc = mod.KVCompressor(None, None)
    results = []
    noise = torch.randn(80, 128, generator=torch.Generator().manual_seed(1)) * 16
    for refs in (_refs(), _refs(held=noise)):
        monkeypatch.setattr(enc, "_references", lambda kv, info, refs=refs: refs)
        observe(enc, kv, hidden)
        results.append(enc.diagnose_alloc(kv, {}))
        assert not enc.seen
    (plain, ungated, gated, est_plain, est_alloc, accept, moved, heads, rows, rows_alloc), other = results
    assert heads == 8 and rows == 8 * 8 and est_alloc <= est_plain + 1e-6
    assert gated == (ungated if accept else plain)
    # Positions 4 mod 5 only score: every decision and count is the same with different held-out queries.
    assert other[3:] == results[0][3:]


def test_alloc_plain_matches_swap_probe(tmp_path, monkeypatch):
    mod, kv, hidden, _, _ = _synthetic(tmp_path, 8)
    enc = mod.KVCompressor(None, None)
    monkeypatch.setattr(enc, "_references", lambda kv, info: _refs())
    observe(enc, kv, hidden)
    plain = enc.diagnose_alloc(kv, {})[0]
    observe(enc, kv, hidden)
    noop = enc.diagnose_swap(kv, {})[0]
    assert plain > 0 and abs(plain - noop) <= 1e-4 * noop
