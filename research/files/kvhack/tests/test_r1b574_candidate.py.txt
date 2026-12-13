"""Frozen r1b/574 candidate: baked configuration and genuine serialized-object round trip."""
import hashlib
import importlib.util
import io
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / "solutions" / "r1b574_k16v18"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_candidate():
    spec = importlib.util.spec_from_file_location("r1b574_candidate_test", CANDIDATE / "compress.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frozen_files_and_configuration():
    assert sha256(CANDIDATE / "compress.py") == "8dfe404d57c62bb8a19fb159f9004f98c8be28343e84f6e9fb8ca5fb6c8f294e"
    assert sha256(CANDIDATE / "assets.pt") == "3164217bd61745a264b4fbf2ec7f3154cc777c75942e2a3eb6fe7751845dca24"
    source = (CANDIDATE / "compress.py").read_text()
    assert "os.environ" not in source
    assert "sys.path" not in source
    module = load_candidate()
    codec = module.KVCompressor(None, None)
    assert codec.keep == 0.2
    assert codec.step == (1.6, 1.8)
    assert codec.tailstep == 0.5
    assert codec.norm == ("row", "0")
    assert codec.rownorm is False and codec.pred is None and codec.tiers is None
    assert (CANDIDATE / "assets.pt").stat().st_size < 100 << 20


def test_frozen_serialized_fresh_decoder_round_trip(monkeypatch):
    module = load_candidate()
    original_load = module.load_assets

    def two_layers(path):
        asset = original_load(path)
        for key in ("w", "b", "q", "scale", "var"):
            asset[key] = asset[key][:2]
        return asset

    monkeypatch.setattr(module, "load_assets", two_layers)
    monkeypatch.setattr(module, "SINK", 4)
    monkeypatch.setattr(module, "TAIL", 6)
    generator = torch.Generator().manual_seed(574)
    n, heads, dim = 70, 8, 128
    kv = []
    for _ in range(2):
        k = torch.randn(1, heads, n, dim, generator=generator).bfloat16()
        v = torch.randn(1, heads, n, dim, generator=generator).bfloat16()
        kv.append((k, v))
    codec = module.KVCompressor(None, None)
    codec.seen = {layer: torch.rand(heads, n, generator=generator) for layer in range(2)}
    with torch.inference_mode():
        obj = codec.compress(kv, None, {})
        assert obj["norm"][0].dtype == torch.int8 and obj["norm"][0].numel() > 0
        assert obj["norm"][1] is None
        buffer = io.BytesIO()
        torch.save(obj, buffer)
        buffer.seek(0)
        serialized = torch.load(buffer, map_location="cpu", weights_only=True)
        decoded = module.KVCompressor(None, None).decompress(serialized)
    assert len(decoded) == 2
    assert buffer.tell() > 1000
    for (k, v, mask), (original_k, original_v) in zip(decoded, kv):
        assert k.shape == original_k.shape and v.shape == original_v.shape
        assert k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16
        assert torch.isfinite(k.float()).all() and torch.isfinite(v.float()).all()
        assert mask.shape == (1, heads, n) and mask.any()
