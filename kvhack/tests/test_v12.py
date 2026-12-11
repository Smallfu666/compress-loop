import io
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from test_v11 import make_assets, make_layer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solutions import v11, v12
from tools import pack_v12


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    for key in list(os.environ):
        if key.startswith("KVH_"):
            monkeypatch.delenv(key)


def archive(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def assert_same(actual, expected):
    assert len(actual) == len(expected)
    for layer, want in zip(actual, expected):
        assert len(layer) == len(want)
        for x, y in zip(layer, want):
            assert torch.equal(x, y)


def compress(module, kv, hidden):
    codec = module.KVCompressor(None, None)
    for l, h in enumerate(hidden):
        codec.observe_prefill(l, h, None, None, None)
    return codec.compress(kv, None, {})


def restored(module, saved):
    codec = module.KVCompressor(None, None)
    return codec.decompress(torch.load(io.BytesIO(saved), weights_only=True))


@pytest.mark.parametrize("matches,window", [(0, 3), (1, 32), (2, 255)])
def test_integer_prediction(matches, window):
    rng = torch.Generator().manual_seed(512)
    blocks = [torch.randint(-32768, 32768, (n, d), dtype=torch.int16, generator=rng)
              for n, d in [(1, 1), (3, 7), (513, 12), (256, 2), (255, 13)] * 2]
    blocks[2][::2] = -32768
    blocks[2][1::2] = 32767
    obj = torch.load(io.BytesIO(archive(v12.encode_fine(blocks, matches, window))), weights_only=True)
    actual = list(v12.decode_fine(obj, [q.shape for q in blocks], matches, "cpu"))
    assert len(actual) == len(blocks)
    assert all(torch.equal(a, b) for a, b in zip(actual, blocks))
    assert (obj[2] is None) == (matches == 0)
    if matches:
        lags = v12._unzip(obj[2], "cpu").view(-1, matches, v12.FRAME).long()
        rank = torch.arange(1, v12.FRAME + 1)
        assert ((lags == 0) | ((lags >= 3) & (lags <= window) & (lags < rank))).all()
        assert (lags > 0).any(0).any(-1).all()
        if matches == 2:
            assert ((lags[:, 0] == 0) | (lags[:, 0] != lags[:, 1])).all()


def test_wrapped_residual():
    # At rank two the residual 32767 - (-32768) is carried as signed int16 -1.
    q = torch.tensor([[-32768], [32767], [-32768]], dtype=torch.int16)
    shape = [q.shape]
    history = v12._Frames(shape, q.device).pack([q])
    weights = torch.tensor([[[64], [0]]], dtype=torch.int8)
    err, _, _ = v12._residual(history, 1, 4, None, None, torch.arange(1, 4), 3, 0, weights)
    assert err.flatten().tolist() == [-32768, -1, 1]
    obj = ([v12.encode_ints(err.flatten())], v12._side_bytes(weights), None)
    assert torch.equal(next(v12.decode_fine(obj, shape, 0, q.device)), q)


@pytest.mark.parametrize("n,fraction", [(3, 0.20), (94, 0.20), (287, 0), (1961, 0.20)])
def test_v11_compatibility(tmp_path, monkeypatch, n, fraction):
    path = tmp_path / "assets.pt"
    assets = make_assets(path, 2, 3, 32)
    # Mix active directions, empty heads, and dense bases in the same batch.
    assets["var"] = assets["var"].clone()
    assets["var"][0, 0, 0] = 0
    rng = torch.Generator().manual_seed(73)
    kv = [make_layer(assets, l, n, rng) for l in range(2)]
    assets["q"] = torch.randint(-100, 101, assets["q"].shape, dtype=torch.int8, generator=rng)
    torch.save(assets, path)
    hidden = [torch.randn(1, n, 16, generator=rng).bfloat16() for _ in kv]
    monkeypatch.setenv("KVH_ASSETS", str(path))
    monkeypatch.setenv("KVH_FINE", str(fraction))
    baseline = archive(compress(v11, kv, hidden))
    want = restored(v11, baseline)
    monkeypatch.setenv("KVH_PRED", "0")
    disabled = archive(compress(v12, kv, hidden))
    assert disabled == baseline
    assert_same(restored(v12, disabled), want)
    monkeypatch.setenv("KVH_PRED", "1")
    obj = compress(v12, kv, hidden)
    assert ("pred" in obj) == (n == 1961)
    assert_same(restored(v12, archive(obj)), want)


def repeated_cache(path):
    layers, heads, dim, period = 2, 3, 64, 53
    n = period * 100
    assets = make_assets(path, layers, heads, dim)
    rng = torch.Generator().manual_seed(461)
    # Repeat the canonical key before applying RoPE at the actual, increasing positions.
    cos, sin = v11.rope_cos_sin(n, dim, "cpu")
    kv, hidden = [], []
    for l in range(layers):
        phase = torch.randn(2, heads, period, dim, generator=rng)
        k, v = phase.repeat(1, 1, n // period, 1)
        k = v11.rope(k.transpose(0, 1), cos, sin).transpose(0, 1)
        kv.append((k[None].bfloat16().contiguous(), v[None].bfloat16().contiguous()))
        hidden.append(torch.randn(1, period, 16, generator=rng).repeat(1, n // period, 1).bfloat16())
    return kv, hidden


def test_repeated_segments(tmp_path, monkeypatch):
    path = tmp_path / "assets.pt"
    kv, hidden = repeated_cache(path)
    for key, value in (("KVH_ASSETS", str(path)), ("KVH_FINE", "0.20"), ("KVH_COARSE", "0"),
                       ("KVH_TAIL", "128")):
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("KVH_PRED", "0")
    plain = archive(compress(v12, kv, hidden))
    plain_kv = restored(v12, plain)
    monkeypatch.setenv("KVH_PRED", "1")
    obj = compress(v12, kv, hidden)
    saved = archive(obj)
    got = restored(v12, saved)
    assert_same(got, plain_kv)
    streams, weights, offsets = obj["pred"]
    print(f"repeated CPU archive off={len(plain)} on={len(saved)} "
          f"weights={weights.numel()} offsets={offsets.numel()} "
          f"fine_residual={sum(p.numel() + 2 * e.numel() for _, p, e in streams)}")
    assert len(saved) * 2 <= len(plain)
    assert all(coarse is None for _, coarse in obj["streams"])
    fine = v11.unpack_mask(obj["mask"], 6, 5300 - 4 - 128).view(2, 3, -1)
    monkeypatch.setenv("KVH_COARSE", "4")
    soft = restored(v11, archive(compress(v11, kv, hidden)))
    for l, (k, v, mask) in enumerate(got):
        assert mask[:, :, :4].all() and mask[:, :, -128:].all()
        assert torch.equal(mask[0, :, 4:-128], fine[l])
        assert torch.equal(k[mask], soft[l][0][mask])
        assert torch.equal(v[mask], soft[l][1][mask])
    assert sum(int(layer[2].sum()) for layer in got) == 4 * 6 + round(0.2 * (5300 - 4) * 6)


@pytest.mark.parametrize("fraction,coarse,matches,window", [
    ("0.20", "4", 2, 128), ("0.20", "0", 2, 128), ("0.15", "0", 2, 128), ("0.15", "0", 1, 47),
])
def test_packed_in_fresh_process(tmp_path, monkeypatch, fraction, coarse, matches, window):
    from importlib.util import module_from_spec, spec_from_file_location

    path = tmp_path / "params.pt"
    assets = make_assets(path, 1, 2, 16)
    klt, kvzap, out = tmp_path / "klt.pt", tmp_path / "kvzap.pt", tmp_path / "packed"
    torch.save(dict(head_all=(assets["q"].float(), assets["var"])), klt)
    torch.save(dict(w=assets["w"], b=assets["b"]), kvzap)
    pack_v12.main(["--klt", str(klt), "--kvzap", str(kvzap), "--unit", "head", "--fit", "all",
                   "--out-dir", str(out), "KVH_FINE=" + fraction, "KVH_COARSE=" + coarse,
                   "KVH_PRED=1", f"KVH_WINDOW={window}", f"KVH_MATCHES={matches}"])
    assert {p.name for p in out.iterdir()} == {"assets.pt", "compress.py"}
    assert "os.environ" not in (out / "compress.py").read_text()
    for key, value in (("KVH_ASSETS", "missing"), ("KVH_PRED", "0"), ("KVH_MATCHES", "0")):
        monkeypatch.setenv(key, value)
    spec = spec_from_file_location("packed", out / "compress.py")
    packed = module_from_spec(spec)
    spec.loader.exec_module(packed)
    codec = packed.KVCompressor(None, None)
    assert (codec.keep, codec.coarse, codec.pred, codec.window, codec.matches) == (
        float(fraction), float(coarse), 1, window, matches)
    rng = torch.Generator().manual_seed(987)
    kv = [make_layer(assets, 0, 1300, rng)]
    hidden = [torch.randn(1, 1300, 16, generator=rng)]
    obj = compress(packed, kv, hidden)
    assert "pred" in obj
    torch.save(obj, tmp_path / "obj.pt")
    subprocess.run([sys.executable, "-I", "-B", "-c", """
import runpy, torch
codec = runpy.run_path("packed/compress.py")["KVCompressor"](None, None)
torch.save(codec.decompress(torch.load("obj.pt", weights_only=True)), "restored.pt")
"""], cwd=tmp_path, check=True)
    expected = codec.decompress(obj)
    assert_same(torch.load(tmp_path / "restored.pt", weights_only=True), expected)
