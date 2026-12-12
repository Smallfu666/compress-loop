"""KVH_SINK_EXACT: the first SINK tokens are stored as the original bf16, everything else is unchanged.

python -m pytest tests/test_v10_sink_exact.py -q
"""
import io

import pytest
import torch

import test_v10 as base
from test_v10 import SINK, build, make_kv, pattern_scores, small, v10  # noqa: F401  `small` is test_v10's autouse fixture


def roundtrip(comp, kv):
    comp.seen = {l: pattern_scores()[l] for l in range(base.L)}
    obj = comp.compress(kv, None, {})
    buf = io.BytesIO()
    torch.save(obj, buf)
    return comp.decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=False)), buf.tell()


@pytest.mark.parametrize("pack2", ["0", "1"])
def test_exact_sinks_are_bit_identical(tmp_path, monkeypatch, pack2):
    monkeypatch.setenv("KVH_PACK2", pack2)
    monkeypatch.setattr(v10, "SINK_EXACT", True)
    comp = build(tmp_path, monkeypatch, keep=0.3, step=(1.6, 1.5), tailstep=0.5)
    kv = make_kv(seed=3)
    out, _ = roundtrip(comp, kv)
    for o, (k, v) in zip(out, kv):
        assert torch.equal(o[0][0, :, :SINK].bfloat16(), k[0, :, :SINK])
        assert torch.equal(o[1][0, :, :SINK].bfloat16(), v[0, :, :SINK])
        assert o[2][0, :, :SINK].all()


def test_only_the_sinks_change(tmp_path, monkeypatch):
    """Body and tail rows decode identically with and without exact sinks; only the archive grows."""
    kv = make_kv(seed=5)
    monkeypatch.setattr(v10, "SINK_EXACT", False)
    plain, plain_bytes = roundtrip(build(tmp_path, monkeypatch, keep=0.3, step=(1.6, 1.5), tailstep=0.5), kv)
    monkeypatch.setattr(v10, "SINK_EXACT", True)
    exact, exact_bytes = roundtrip(build(tmp_path, monkeypatch, keep=0.3, step=(1.6, 1.5), tailstep=0.5), kv)
    for a, b in zip(plain, exact):
        assert torch.equal(a[2], b[2])
        for i in (0, 1):
            assert torch.equal(a[i][..., SINK:, :], b[i][..., SINK:, :])
            assert not torch.equal(a[i][..., :SINK, :], b[i][..., :SINK, :])
    assert exact_bytes > plain_bytes


def test_side_packing_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(v10, "SINK_EXACT", True)
    monkeypatch.setattr(v10, "SIDE", True)
    comp = build(tmp_path, monkeypatch, keep=0.3, step=(1.6, 1.5), tailstep=0.5)
    comp.seen = {l: pattern_scores()[l] for l in range(base.L)}
    with pytest.raises(ValueError, match="KVH_SINK_EXACT"):
        comp.compress(make_kv(seed=1), None, {})
