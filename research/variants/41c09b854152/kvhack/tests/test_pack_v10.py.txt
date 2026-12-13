"""Pack v10 into the two submitted files: the result must run on its own and match solutions/v10.py bit for bit.

python -m pytest tests/test_pack_v10.py -q
"""
import importlib.util
import io
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import solutions.v10 as v10  # noqa: E402

L, H, D, N = 2, 2, 8, 70
SINK, TAIL = 2, 6
KEEP, STEP, TAILSTEP = 0.4, 0.05, 0.5
ENV = {"KVH_KEEP": str(KEEP), "KVH_STEP_K": str(STEP), "KVH_STEP_V": str(STEP),
       "KVH_TAILSTEP": str(TAILSTEP), "KVH_ROWNORM": "0", "KVH_LOG": ""}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    # Compile from source each time: a packed compress.py rewritten within a second at the same size would
    # otherwise be loaded from a stale .pyc.
    exec(compile(open(path).read(), str(path), "exec"), mod.__dict__)
    return mod


pack = load(ROOT / "tools" / "pack_v10.py", "pack_v10")


def fake_store(seed=0):
    g = torch.Generator().manual_seed(seed)
    hb, lb = torch.empty(L, 2, H, D, D), torch.empty(L, 2, H * D, H * D)
    for l in range(L):
        for j in (0, 1):
            for h in range(H):
                hb[l, j, h] = torch.linalg.qr(torch.randn(D, D, generator=g))[0]
            lb[l, j] = torch.linalg.qr(torch.randn(H * D, H * D, generator=g))[0]
    hvar = torch.linspace(2.0, 0.2, D).repeat(L, 2, H, 1)
    lvar = torch.linspace(2.0, 0.2, H * D).repeat(L, 2, 1)
    return {"head_all": (hb.half(), hvar), "head_kept": (hb.half(), hvar),
            "lay_all": (lb.half(), lvar), "lay_kept": (lb.half(), lvar)}


def basis_shape(unit):
    return (L, 2, H, D, D) if unit == "head" else (L, 2, H * D, H * D)


@pytest.fixture(scope="module", params=["layer", "head"])
def packed(request, tmp_path_factory):
    unit = request.param
    d = tmp_path_factory.mktemp("pack_" + unit)
    klt, kvzap = d / "klt.pt", d / "kvzap.pt"
    torch.save(fake_store(), klt)
    torch.save(dict(w=torch.randn(L, H, 8) * 0.1, b=torch.randn(L, H) * 0.1), kvzap)
    out = d / "packed"
    pack.main(["--klt", str(klt), "--kvzap", str(kvzap), "--unit", unit, "--fit", "all",
               "--out-dir", str(out)] + [f"{k}={v}" for k, v in ENV.items()])
    return unit, out


def test_packed_compress_is_standalone(packed):
    unit, out = packed
    src = (out / "compress.py").read_text()
    assert "os.environ" not in src
    assert "import tcoder" not in src and "tcoder.encode" not in src and "tcoder.decode" not in src
    assert "sys.path" not in src
    mod = load(out / "compress.py", "packed_compress_standalone")
    assert callable(mod.rans_encode) and callable(mod.rans_decode)
    assert "tcoder" not in vars(mod)
    # the default assets path is next to compress.py, so a submission needs no KVH_ASSETS
    assert mod.KVCompressor(None, None).keep == KEEP


def test_packed_loads_without_solutions_on_sys_path(packed, monkeypatch):
    sol = (ROOT / "solutions").resolve()
    monkeypatch.setattr(sys, "path", [p for p in sys.path if Path(p or ".").resolve() != sol])
    unit, out = packed
    mod = load(out / "compress.py", "packed_compress_nopath")
    assert callable(mod.KVCompressor)


def test_packed_assets_format(packed):
    unit, out = packed
    a = torch.load(out / "assets.pt", weights_only=True)
    assert sorted(a) == ["b", "q", "scale", "unit", "var", "w"]
    assert a["q"].dtype == torch.int8 and a["unit"] == unit
    assert tuple(a["q"].shape) == basis_shape(unit)
    assert tuple(a["scale"].shape) == basis_shape(unit)[:-2] + (D if unit == "head" else H * D,)
    assert a["scale"].dtype == torch.float32
    assert tuple(a["var"].shape) == basis_shape(unit)[:-1] and a["var"].dtype == torch.float32
    basis = fake_store()[f"{'head' if unit == 'head' else 'lay'}_all"][0].float()
    assert float((a["q"].float() * a["scale"].float().unsqueeze(-2) - basis).abs().max()) < 1e-2


def test_packed_basis_is_orthonormal(packed):
    unit, out = packed
    mod = load(out / "compress.py", "packed_compress_qr")
    a = torch.load(out / "assets.pt", weights_only=True)
    B = mod.orthonormal(a["q"], a["scale"], "cpu")
    eye = torch.eye(B.shape[-1]).expand_as(B)
    assert float((B.transpose(-1, -2) @ B - eye).abs().max()) < 1e-4
    raw = a["q"].double() * a["scale"].double().unsqueeze(-2)
    # the int8 copy alone is not orthonormal, so the QR step is what makes the two processes agree
    assert float((raw.transpose(-1, -2) @ raw - eye).abs().max()) > 1e-5


def make_kv(seed=0):
    g = torch.Generator().manual_seed(seed)
    cos, sin = v10.rope_cos_sin(N, D, "cpu")
    kv = []
    for _ in range(L):
        out = []
        for _ in (0, 1):
            x = torch.randn(N, H, D, generator=g)
            x = x * (torch.rand(H, generator=g) * 2 + 0.5)[None, :, None]
            out.append(x + torch.randn(H, D, generator=g)[None])
        kv.append((v10.rope(out[0], cos, sin).transpose(0, 1)[None].bfloat16(),
                   out[1].transpose(0, 1)[None].bfloat16()))
    return kv


def test_packed_matches_v10_bit_for_bit(packed, monkeypatch):
    unit, out = packed
    mod = load(out / "compress.py", "packed_compress_bits")
    for m in (mod, v10):
        monkeypatch.setattr(m, "SINK", SINK)
        monkeypatch.setattr(m, "TAIL", TAIL)
    monkeypatch.setenv("KVH_ASSETS", str(out / "assets.pt"))
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    kv = make_kv()
    scores = {l: torch.randn(H, N, generator=torch.Generator().manual_seed(l)) for l in range(L)}
    got = {}
    for name, cls in (("v10", v10.KVCompressor), ("packed", mod.KVCompressor)):
        comp = cls(None, None)
        comp.seen = {l: scores[l].clone() for l in range(L)}
        buf = io.BytesIO()
        torch.save(comp.compress(kv, None, {}), buf)
        got[name] = comp.decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=True))
    for a, b in zip(got["v10"], got["packed"]):
        for i in range(3):
            assert torch.equal(a[i], b[i])
    assert int(got["v10"][0][2].sum()) > SINK * H  # a real round trip, not two empty caches
