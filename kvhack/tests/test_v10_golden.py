"""solutions/v10.py must stay bit-for-bit what it was before the per-head path was vectorised.

tests/v10_ref.py is that earlier file, copied unchanged: compress() there codes one (layer, K/V, head) block per
Python iteration, while the new code takes a layer's heads together.  The masks, the rounded symbols and the
restored cache have to come out identical, not merely close, because a difference of one symbol changes the
distortion a landed candidate is compared on.

python -m pytest tests/test_v10_golden.py -q
"""
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "solutions"))
sys.path.insert(0, str(ROOT / "tests"))  # v10_ref.py

import solutions.v10 as new  # noqa: E402
import v10_ref as ref  # noqa: E402

L, H, D = 3, 2, 16
SINK, TAIL = 2, 6


@pytest.fixture(autouse=True)
def small(monkeypatch):
    for m in (new, ref):
        monkeypatch.setattr(m, "SINK", SINK)
        monkeypatch.setattr(m, "TAIL", TAIL)
    for k in ("KVH_KEEP", "KVH_STEP_K", "KVH_STEP_V", "KVH_TAILSTEP", "KVH_ROWNORM",
              "KVH_ASSETS", "KVH_LOG"):
        monkeypatch.delenv(k, raising=False)


def assets_dict(path, l=L, h=H, d=D, unit="head", seed=0):
    """An assets.pt for both modules: int8 basis, one scale per column, and one fixed variance per coordinate."""
    g = torch.Generator().manual_seed(seed)
    if unit == "head":
        basis = torch.randn(l, 2, h, d, d, generator=g)
        var = torch.randn(l, 2, h, d, generator=g).pow(2) + 0.01
    else:
        basis = torch.randn(l, 2, h * d, h * d, generator=g)
        var = torch.randn(l, 2, h * d, generator=g).pow(2) + 0.01
    scale = basis.abs().amax(-2, keepdim=True).clamp_min(1e-30) / 127
    q = (basis / scale).round().clamp(-127, 127).to(torch.int8)
    torch.save(dict(w=torch.zeros(l, h, 8), b=torch.zeros(l, h), q=q, scale=scale.squeeze(-2),
                    var=var.float(), unit=unit), path)


def build(monkeypatch, path, module, unit="head", keep=1.0, step=(0.05, 0.05), tailstep=0.5, rownorm=False):
    for k, v in (("KVH_ASSETS", str(path)), ("KVH_KEEP", str(keep)), ("KVH_STEP_K", str(step[0])),
                 ("KVH_STEP_V", str(step[1])), ("KVH_TAILSTEP", str(tailstep)),
                 ("KVH_ROWNORM", "1" if rownorm else "0")):
        monkeypatch.setenv(k, v)
    return module.KVCompressor(None, None)


def make_kv(n, seed=0, l=L, h=H, d=D):
    """The harness layout: K post-RoPE and V, [1, heads, tokens, dim], bf16."""
    g = torch.Generator().manual_seed(seed)
    cos, sin = new.rope_cos_sin(n, d, "cpu")
    kv = []
    for _ in range(l):
        out = []
        for _ in (0, 1):
            x = torch.randn(n, h, d, generator=g) * (torch.rand(n, 1, 1, generator=g) + 0.3)
            out.append(x + torch.randn(h, d, generator=g)[None] * 2)
        kv.append((new.rope(out[0], cos, sin).transpose(0, 1)[None].bfloat16(),
                   out[1].transpose(0, 1)[None].bfloat16()))
    return kv


def same(a, b, path="obj"):
    """Recursive exact comparison: same keys in the same order, same dtype and shape, equal values."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), (path, list(a) if isinstance(a, dict) else a)
        for k in a:
            same(a[k], b[k], f"{path}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), (path, type(a), type(b), len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    elif isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape, \
            (path, a.dtype, a.shape, getattr(b, "dtype", None), getattr(b, "shape", None))
        if not torch.equal(a, b):
            raise AssertionError(f"{path}: {int((a != b).sum())} of {a.numel()} values differ, "
                                 f"max |delta| {float((a.float() - b.float()).abs().max()) if a.numel() else 0.0}")
    else:
        assert type(a) is type(b) and a == b, (path, a, b)


@pytest.mark.parametrize("n", [5, 40, 300])
@pytest.mark.parametrize("rownorm", [False, True])
@pytest.mark.parametrize("keep", [1.0, 0.3])
@pytest.mark.parametrize("unit", ["head", "layer"])
def test_bitwise_identical(tmp_path, monkeypatch, unit, keep, rownorm, n):
    path = tmp_path / "assets.pt"
    assets_dict(path, unit=unit)
    old = build(monkeypatch, path, ref, unit=unit, keep=keep, rownorm=rownorm)
    fresh = build(monkeypatch, path, new, unit=unit, keep=keep, rownorm=rownorm)
    g = torch.Generator().manual_seed(n)
    scores = {l: torch.randn(H, n, generator=g) for l in range(L)}  # per-head keep sets of different lengths
    kv = make_kv(n, seed=n)
    old.seen = {l: s.clone() for l, s in scores.items()}
    fresh.seen = {l: s.clone() for l, s in scores.items()}
    a = old.compress(kv, None, {})
    b = fresh.compress(kv, None, {})
    assert torch.equal(old._B, fresh._B)  # the same basis on both sides, or the comparison proves nothing
    same(a, b)
    same(old.decompress(a), fresh.decompress(b))


@pytest.mark.parametrize("unit", ["head", "layer"])
def test_bitwise_identical_after_a_save_roundtrip(tmp_path, monkeypatch, unit):
    # The object a second process decompresses has been through pickle; the vectorised path must still agree.
    path = tmp_path / "assets.pt"
    assets_dict(path, unit=unit, seed=1)
    old = build(monkeypatch, path, ref, unit=unit, keep=0.5, rownorm=True)
    fresh = build(monkeypatch, path, new, unit=unit, keep=0.5, rownorm=True)
    g = torch.Generator().manual_seed(2)
    kv = make_kv(120, seed=3)
    scores = {l: torch.randn(H, 120, generator=g) for l in range(L)}
    for comp in (old, fresh):
        comp.seen = {l: s.clone() for l, s in scores.items()}
    a = old.compress(kv, None, {})
    b = fresh.compress(kv, None, {})
    buf = tmp_path / "obj.pt"
    torch.save(b, buf)
    same(a, torch.load(buf, weights_only=False))
    same(old.decompress(torch.load(buf, weights_only=False)), fresh.decompress(torch.load(buf, weights_only=False)))


def test_prints_cpu_seconds(tmp_path, monkeypatch):
    """Not a threshold: L=36, H=8, dim=128, n=2000, KEEP=0.2 on CPU, old against new, both directions.

    The rANS codec is the same work in both versions and takes most of a CPU second, so the block is timed twice:
    once with it, once with a pass-through stub that leaves only the part this change touches.  The machine is
    shared, so each number is the best of two runs.
    """
    l, h, d, n = 36, 8, 128, 2000
    path = tmp_path / "assets.pt"
    assets_dict(path, l=l, h=h, d=d, seed=4)
    old = build(monkeypatch, path, ref, keep=0.2, step=(0.5, 0.7), tailstep=0.5)
    fresh = build(monkeypatch, path, new, keep=0.2, step=(0.5, 0.7), tailstep=0.5)
    g = torch.Generator().manual_seed(5)
    scores = {i: torch.randn(h, n, generator=g) for i in range(l)}
    kv = make_kv(n, seed=6, l=l, h=h, d=d)

    class Stub:
        def encode(self, sym, grp, ngroups, streams=0):
            return dict(sym=sym.clone())

        def decode(self, obj, grp):
            return obj["sym"]

    def run(comp):
        best = None
        for _ in range(2):
            comp.seen = {i: s.clone() for i, s in scores.items()}
            t0 = time.perf_counter()
            obj = comp.compress(kv, None, {})
            t1 = time.perf_counter()
            out = comp.decompress(obj)
            t2 = time.perf_counter()
            t = (t1 - t0, t2 - t1)
            best = t if best is None else (min(best[0], t[0]), min(best[1], t[1]))
        return best, obj, out

    got = {}
    for name, comp in (("ref", old), ("new", fresh)):
        got[name] = run(comp)
    same(got["ref"][1], got["new"][1])
    same(got["ref"][2], got["new"][2])
    print(f"\nunit=head L={l} H={h} dim={d} n={n} keep=0.2 on CPU, best of 2:")
    print(f"  rANS codec   compress ref {got['ref'][0][0]:5.2f}s new {got['new'][0][0]:5.2f}s   "
          f"decompress ref {got['ref'][0][1]:5.2f}s new {got['new'][0][1]:5.2f}s")
    codec = (ref.tcoder, new.tcoder)
    ref.tcoder = new.tcoder = Stub()
    try:
        for name, comp in (("ref", old), ("new", fresh)):
            got[name] = run(comp)
    finally:
        ref.tcoder, new.tcoder = codec
    same(got["ref"][1], got["new"][1])
    print(f"  codec stubbed compress ref {got['ref'][0][0]:5.2f}s new {got['new'][0][0]:5.2f}s   "
          f"decompress ref {got['ref'][0][1]:5.2f}s new {got['new'][0][1]:5.2f}s")
