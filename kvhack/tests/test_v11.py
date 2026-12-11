import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solutions import v10, v11
from tools import pack_v11


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    for key in list(os.environ):
        if key.startswith("KVH_"):
            monkeypatch.delenv(key)


def make_assets(path, layers, heads, dim):
    rng = torch.Generator().manual_seed(10)
    shape = (layers, 2, heads, dim)
    order = torch.rand(shape, generator=rng).argsort(-1)
    signs = torch.randint(2, shape, generator=rng, dtype=torch.int8) * 2 - 1
    q = torch.zeros((*shape, dim), dtype=torch.int8).scatter_(-2, order.unsqueeze(-2), signs.unsqueeze(-2))
    rank = torch.arange(1, dim + 1).float()
    var = torch.stack((rank.pow(-1.2), rank.pow(-0.5)))
    var = (var / var.mean(-1, keepdim=True))[None, :, None].expand(shape)
    assets = dict(w=torch.randn(layers, heads, 16, generator=rng), b=torch.randn(layers, heads, generator=rng),
                  q=q, scale=torch.ones(shape), var=var, unit="head")
    torch.save(assets, path)
    return assets


def make_layer(assets, l, n, rng):
    heads, dim = assets["var"].shape[2:]
    cos, sin = v11.rope_cos_sin(n, dim, "cpu")
    layer = []
    for j in (0, 1):
        y = torch.randn(heads, n, dim, generator=rng) * assets["var"][l, j].sqrt()[:, None, :]
        x = torch.bmm(y, assets["q"][l, j].float().transpose(1, 2))
        x += torch.randn(heads, 1, dim, generator=rng) * 0.6
        if j == 0:
            x = v11.rope(x.transpose(0, 1), cos, sin).transpose(0, 1)
        layer.append(x.unsqueeze(0).bfloat16().contiguous())
    return tuple(layer)


def test_integer_stream():
    values = torch.cat((torch.zeros(32001), torch.arange(-32768, 32768))).short()
    for q in (values, values[1:], values[:1], values[:0]):
        encoded = v11.encode_ints(q)
        assert encoded[2].numel() == ((q < -7) | (q > 7)).sum()
        assert torch.equal(v11.decode_ints(encoded, "cpu"), q)


def test_realistic_roundtrip(tmp_path, monkeypatch):
    L, H, d, n = 36, 8, 128, 769
    path = tmp_path / "assets.pt"
    assets = make_assets(path, L, H, d)
    monkeypatch.setenv("KVH_ASSETS", str(path))
    comp = v11.KVCompressor(None, None)
    rng = torch.Generator().manual_seed(12)
    kv = []
    for l in range(L):
        hidden = torch.randn(1, n, 16, generator=rng).bfloat16()
        comp.observe_prefill(l, hidden, None, None, None)
        kv.append(make_layer(assets, l, n, rng))

    expected = v10.KVCompressor._select(comp, comp._scores(kv), 4, n - 4, 128)
    c = comp.compress(kv, None, {})
    assert not comp.seen
    fine = v11.unpack_mask(c["mask"], L * H, n - 132).view(L, H, -1)
    assert torch.equal(fine, expected[:, :, :-128]) and expected[:, :, -128:].all()
    tail, sinks = 128 * L * H, 4 * L * H
    fine_count, coarse_count = int(fine.sum()), int((~fine).sum())
    assert fine_count + tail == round(0.2 * L * H * (n - 4))
    assert sinks + fine_count + tail + coarse_count == L * H * n
    assert 0 < fine_count < coarse_count and fine.sum(-1).max() > fine.sum(-1).min()
    buf = io.BytesIO()
    torch.save(c, buf)
    saved, original = buf.tell(), 2 * 2 * L * H * n * d
    assert 0 < saved < original
    print(f"CPU synthetic n={n} original={original} saved={saved} sink={sinks} "
          f"fine_body={fine_count} tail={tail} coarse={coarse_count}")
    buf.seek(0)
    dec = v11.KVCompressor(None, None)
    restored = dec.decompress(torch.load(buf, weights_only=True))
    assert len(restored) == L and not dec.seen
    for layer in restored:
        assert len(layer) == 2
        for x in layer:
            assert x.shape == (1, H, n, d) and x.dtype == torch.bfloat16
            assert torch.isfinite(x).all()

    # A dense reference uses the known orthogonal fixture basis and a per-slot step.
    cos, sin = v11.rope_cos_sin(n, d, "cpu")
    for l in (0, L // 2, L - 1):
        for j, step in enumerate((1., 1.5)):
            raw = kv[l][j][0].float().transpose(0, 1)
            body = (v11.rope(raw, cos, sin, inverse=True) if j == 0 else raw)[4:]
            mu = body.mean(0)
            centered = body - mu
            s = centered.square().mean((0, 2)).sqrt()
            delta = torch.where(expected[l], step, step * comp.coarse)
            delta[:, -128:] = step * 0.5
            delta = delta[:, :, None]
            basis = assets["q"][l, j].float()
            y = torch.bmm((centered / s[None, :, None]).transpose(0, 1), basis)
            q = (y / delta).round()
            spread = assets["var"][l, j].double().sqrt()[:, None, :]
            q[(2 * (spread / delta).log2()).round() < -4] = 0
            x = torch.bmm(q * delta, basis.transpose(1, 2)).transpose(0, 1)
            x = x * s.half().float()[None, :, None] + mu.half().float()
            if j == 0:
                x = v11.rope(x, cos[4:], sin[4:])
            assert torch.equal(restored[l][j][0, :, 4:], x.transpose(0, 1).bfloat16())
            assert q[~expected[l]].abs().sum() > 0


@pytest.mark.parametrize("n,fine", [(3, "0.20"), (17, "0.20"), (177, "0"), (189, "1"), (829, "0.20")])
def test_preserves_v10_rows(tmp_path, monkeypatch, n, fine):
    path = tmp_path / "assets.pt"
    assets = make_assets(path, 2, 2, 16)
    for key, value in (("KVH_ASSETS", str(path)), ("KVH_FINE", fine), ("KVH_KEEP", fine),
                       ("KVH_STEP_K", "1"), ("KVH_STEP_V", "1.5")):
        monkeypatch.setenv(key, value)
    rng = torch.Generator().manual_seed(14)
    kv = [make_layer(assets, l, n, rng) for l in range(2)]
    # Exercise rounding and inversion with a dense basis as well as the permutation used by the dense oracle.
    assets["q"] = torch.randint(-100, 101, assets["q"].shape, dtype=torch.int8, generator=rng)
    torch.save(assets, path)
    comp, old = v11.KVCompressor(None, None), v10.KVCompressor(None, None)
    for l in range(2):
        hidden = torch.randn(1, n, 16, generator=rng).bfloat16()
        for codec in (comp, old):
            codec.observe_prefill(l, hidden, None, None, None)
    obj = old.compress(kv, None, {})
    want = old.decompress(obj)
    got = comp.decompress(comp.compress(kv, None, {}))
    nsink = min(4, n)
    body = v11.unpack_mask(obj["mask"], 4, n - nsink).reshape(2, 2, n - nsink)
    mask = torch.cat((torch.ones(2, 2, nsink, dtype=torch.bool), body), dim=-1)
    for l in range(2):
        for j in (0, 1):
            for h in range(2):
                assert torch.equal(want[l][j][0, h, want[l][2][0, h]], got[l][j][0, h, mask[l, h]])


def test_coarse_with_no_coded_columns(tmp_path, monkeypatch):
    path = tmp_path / "assets.pt"
    assets = make_assets(path, 1, 2, 16)
    monkeypatch.setenv("KVH_ASSETS", str(path))
    monkeypatch.setenv("KVH_FINE", "0")
    monkeypatch.setenv("KVH_COARSE", "100")
    comp = v11.KVCompressor(None, None)
    rng = torch.Generator().manual_seed(15)
    kv = [make_layer(assets, 0, 213, rng)]
    comp.observe_prefill(0, torch.randn(1, 213, 16, generator=rng), None, None, None)
    obj = comp.compress(kv, None, {})
    assert all(coarse is None for _, coarse in obj["streams"])
    k, v = comp.decompress(obj)[0]
    mid = slice(4, 213 - 128)
    cos, sin = v11.rope_cos_sin(213, 16, "cpu")
    want_k = v11.rope(obj["mu"][0, 0].float()[None], cos[mid], sin[mid])
    assert torch.equal(k[0, :, mid], want_k.transpose(0, 1).bfloat16())
    assert torch.equal(v[0, :, mid], obj["mu"][0, 1, :, None].bfloat16().expand_as(v[0, :, mid]))


def test_pack_and_decode_in_isolation(tmp_path, monkeypatch):
    assets = make_assets(tmp_path / "params.pt", 1, 2, 16)
    klt, kvzap, out = tmp_path / "klt.pt", tmp_path / "kvzap.pt", tmp_path / "packed"
    torch.save(dict(head_all=(assets["q"].float(), assets["var"])), klt)
    torch.save(dict(w=assets["w"], b=assets["b"]), kvzap)
    pack_v11.main(["--klt", str(klt), "--kvzap", str(kvzap), "--unit", "head", "--fit", "all",
                   "--out-dir", str(out), "KVH_FINE=0.15", "KVH_COARSE=4", "KVH_TAIL=7"])
    assert {p.name for p in out.iterdir()} == {"assets.pt", "compress.py"}
    assert (out / "assets.pt").stat().st_size <= 100 << 20
    assert (out / "compress.py").stat().st_size <= 1 << 20
    assert "os.environ" not in (out / "compress.py").read_text()
    monkeypatch.setenv("KVH_ASSETS", "missing")
    spec = importlib.util.spec_from_file_location("packed", out / "compress.py")
    packed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packed)
    enc = packed.KVCompressor(None, None)
    assert (enc.keep, enc.coarse, enc.tail) == (0.15, 4, 7)
    rng = torch.Generator().manual_seed(16)
    kv = [make_layer(assets, 0, 94, rng)]
    enc.observe_prefill(0, torch.randn(1, 94, 16, generator=rng), None, None, None)
    obj = enc.compress(kv, None, {})
    torch.save(obj, tmp_path / "obj.pt")
    subprocess.run([sys.executable, "-I", "-B", "-c", """
import runpy, torch
decoder = runpy.run_path("packed/compress.py")["KVCompressor"](None, None)
torch.save(decoder.decompress(torch.load("obj.pt", weights_only=True)), "result.pt")
"""], cwd=tmp_path, check=True)
    result = torch.load(tmp_path / "result.pt", weights_only=True)
    for x, y in zip(enc.decompress(obj)[0], result[0]):
        assert torch.equal(x, y)


def test_pool_keeps_the_span_around_a_strong_slot():
    c = v11.KVCompressor.__new__(v11.KVCompressor)
    c.keep, c.pool = 3 / 40, 3
    s = torch.zeros(1, 1, 44)
    s[0, 0, 4 + 20] = 5.0  # one strong slot in the body after 4 sinks
    fine = c._select(s, 4, 0)[0, 0]
    assert fine.nonzero().flatten().tolist() == [19, 20, 21]
    c.pool = 1
    assert 20 in c._select(s, 4, 0)[0, 0].nonzero().flatten().tolist()
