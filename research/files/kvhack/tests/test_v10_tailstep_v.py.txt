"""KVH_TAILSTEP_V: tail V gets its own step factor; K, body rows and masks are unchanged, and the archive shrinks."""
import torch

from test_v10 import build, make_kv, small  # noqa: F401
from test_v10_sink_exact import roundtrip


def test_tail_v_only(tmp_path, monkeypatch):
    kv = make_kv(seed=7)
    monkeypatch.delenv("KVH_TAILSTEP_V", raising=False)
    base, base_bytes = roundtrip(build(tmp_path, monkeypatch, keep=0.3, step=(1.6, 1.5), tailstep=0.5), kv)
    monkeypatch.setenv("KVH_TAILSTEP_V", "0.75")
    coarse, coarse_bytes = roundtrip(build(tmp_path, monkeypatch, keep=0.3, step=(1.6, 1.5), tailstep=0.5), kv)
    for a, b in zip(base, coarse):
        assert torch.equal(a[2], b[2])
        assert torch.equal(a[0], b[0])
        assert not torch.equal(a[1], b[1])
    assert coarse_bytes < base_bytes


def test_equal_factor_decodes_like_default(tmp_path, monkeypatch):
    kv = make_kv(seed=8)
    monkeypatch.delenv("KVH_TAILSTEP_V", raising=False)
    base, _ = roundtrip(build(tmp_path, monkeypatch, keep=0.3, step=(1.6, 1.5), tailstep=0.5), kv)
    monkeypatch.setenv("KVH_TAILSTEP_V", "0.5")
    same, _ = roundtrip(build(tmp_path, monkeypatch, keep=0.3, step=(1.6, 1.5), tailstep=0.5), kv)
    for a, b in zip(base, same):
        for i in range(3):
            assert torch.equal(a[i], b[i])
