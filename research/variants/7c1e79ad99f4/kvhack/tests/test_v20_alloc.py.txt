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


import io  # noqa: E402

import pytest  # noqa: E402

from test_pack_v10 import load  # noqa: E402
from test_v10_pred import D, L, case, fit_pred, serialize  # noqa: E402,F401
from test_v20 import Forbidden, Tokenizer, small  # noqa: E402,F401
from tools import pack_v20  # noqa: E402


@pytest.fixture
def allocated(case, tmp_path):
    paths, _, _, _ = case
    pred = tmp_path / "pred.pt"
    fit_pred.main([*paths, "--layers", "previous", "--ctx-temporal", "linear", "--out", str(pred)])
    qk = tmp_path / "qk.pt"
    torch.save(dict(u=torch.linspace(0.5, 1.5, D).expand(L, D)), qk)
    dst = tmp_path / "alloc"
    pack_v20.main([*paths, "--unit", "head", "--fit", "all", "--out-dir", str(dst),
                   "--pred", str(pred), "--pred-previous-layer", "--qk", str(qk),
                   "KVH_MATCH=0", "KVH_ALLOC=1", "KVH_MATCH_Q=24", "KVH_KEEP=0.32", "KVH_STEP_K=1.85",
                   "KVH_STEP_V=1.8", "KVH_TAIL=5", "KVH_TAILSTEP=0.44", "KVH_QK=0.5", "KVH_PRED=ctx",
                   "KVH_CTX_BUCKETS=16", "KVH_CTX_PASSES=3", "KVH_PACK2=1", "KVH_SIDE=0"])
    return load(dst / "compress.py", "alloc_v20")


def test_per_head_steps_decode_exactly(allocated, small, monkeypatch):
    mod = allocated
    model, ids, kv, hidden = small
    info = dict(input_ids=ids, context_length=ids.shape[1], query_window=1)
    enc = mod.KVCompressor(model, Tokenizer())
    heads, n, d = kv[0][0].shape[1:]
    codes = torch.randint(0, 9, (len(kv), heads), generator=torch.Generator().manual_seed(3))
    chosen = {}

    def fixed(S, mask, kv, info, probe=None):
        # Drop a different number of body rows per head, so row counts and steps both vary.
        out = mask.clone()
        for l in range(out.shape[0]):
            for h in range(heads):
                rows = out[l, h, :-mod.TAIL].nonzero().flatten()
                out[l, h, rows[:(l + h) % 3]] = False
        chosen["mask"] = out
        return out, codes

    monkeypatch.setattr(enc, "_alloc", fixed)
    observe(enc, kv, hidden)
    obj = enc.compress(kv, None, info)
    assert torch.equal(obj["hstep"], codes.to(torch.uint8))
    layers = mod.KVCompressor(Forbidden(), Forbidden()).decompress(torch.load(io.BytesIO(serialize(obj)),
                                                                              weights_only=True))
    # Preview the decoded rows the encoder intended, with the same per-head factors.
    basis, var = enc._dev(torch.device("cpu"))
    header = torch.tensor([round(x * 1e4) for x in (*enc.step, enc.tailstep)])
    steps, tail = enc._read_steps(header)
    cos, sin = mod.rope_cos_sin(n, d, torch.device("cpu"))
    enc._hfac = enc._factors(codes)
    layout = enc._layout(chosen["mask"], mod.TAIL, steps, tail, heads, var)
    plain = mod.KVCompressor(Forbidden(), Forbidden())
    for l, (k, v, m) in enumerate(layers):
        for j, got in enumerate((k, v)):
            want = enc._grid(kv[l][j][0].float().transpose(0, 1), layout[l][j], basis[l, j], l, j, cos, sin)[-1]
            for h, (a, _, b) in enumerate(layout[l][j]["spans"]):
                assert torch.equal(got[0, h, m[0, h]][mod.SINK:].float(), want[a:b])
    # Steps really differ from a plain decode of the same archive without the table.
    del obj["hstep"]
    with pytest.raises(Exception):
        torch.testing.assert_close(plain.decompress(torch.load(io.BytesIO(serialize(obj)), weights_only=True))[0][1],
                                   layers[0][1])


def test_real_allocation_roundtrip(allocated, small):
    mod = allocated
    model, ids, kv, hidden = small
    info = dict(input_ids=ids, context_length=ids.shape[1], query_window=1)
    enc = mod.KVCompressor(model, Tokenizer())
    observe(enc, kv, hidden)
    obj = enc.compress(kv, None, info)
    assert not enc.seen and enc._hfac is None and enc.mult is None
    layers = mod.KVCompressor(Forbidden(), Forbidden()).decompress(torch.load(io.BytesIO(serialize(obj)),
                                                                              weights_only=True))
    assert len(layers) == len(kv) and all(m.any() for _, _, m in layers)
