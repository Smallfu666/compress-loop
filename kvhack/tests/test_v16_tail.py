"""CPU contract for solutions/v16_tail.py: python -m pytest tests/test_v16_tail.py -q

v16_tail is v10 plus one knob: the number of last body tokens forced into the budget (KVH_TAIL, default 128).
These tests hold the parity line first (unset and 128 are bit-identical to v10, object and torch.save bytes) and then
measure the budget floor the knob moves, including the case where the forced tail is larger than the whole budget.
"""
import io
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "solutions"))  # where the codecs look for tcoder


def _fake_tcoder():
    m = types.ModuleType("tcoder")
    m.encode = lambda sym, grp, ngroups, streams=0: dict(sym=sym.to(torch.int16).clone(), n=int(sym.numel()))
    m.decode = lambda obj, grp: obj["sym"].to(torch.int16)
    return m


try:  # the real codec when it is there, otherwise the same interface with the symbols stored as int16
    import tcoder  # noqa: F401
except ImportError:
    sys.modules["tcoder"] = _fake_tcoder()

import solutions.v10 as v10  # noqa: E402
import solutions.v16_tail as v16  # noqa: E402

L, H, D, N = 3, 2, 16, 302
SINK = 2
KEEP_ENV = ("KVH_KEEP", "KVH_STEP_K", "KVH_STEP_V", "KVH_TAILSTEP", "KVH_TAIL", "KVH_ROWNORM",
            "KVH_ASSETS", "KVH_LOG")


@pytest.fixture(autouse=True)
def small(monkeypatch):
    for mod in (v10, v16):
        monkeypatch.setattr(mod, "SINK", SINK)
    for k in KEEP_ENV:
        monkeypatch.delenv(k, raising=False)


def basis_store(seed=0):
    g = torch.Generator().manual_seed(seed)
    var = torch.linspace(3.0, 0.05, D)
    var = var / var.mean()
    lvar = torch.linspace(3.0, 0.05, H * D)
    lvar = lvar / lvar.mean()
    store = {}
    for name in ("all", "kept"):
        hb, lb = torch.empty(L, 2, H, D, D), torch.empty(L, 2, H * D, H * D)
        for l in range(L):
            for j in (0, 1):
                for h in range(H):
                    hb[l, j, h] = torch.linalg.qr(torch.randn(D, D, generator=g))[0]
                lb[l, j] = torch.linalg.qr(torch.randn(H * D, H * D, generator=g))[0]
        store[f"head_{name}"] = (hb.half(), var.repeat(L, 2, H, 1).clone())
        store[f"lay_{name}"] = (lb.half(), lvar.repeat(L, 2, 1).clone())
    return store


def assets_dict(store, unit="head", fit="all"):
    basis, var = store[f"{'head' if unit == 'head' else 'lay'}_{fit}"]
    scale = basis.float().abs().amax(-2, keepdim=True).clamp_min(1e-30) / 127
    q = (basis.float() / scale).round().clamp(-127, 127).to(torch.int8)
    return dict(w=torch.zeros(L, H, 8), b=torch.zeros(L, H), q=q, scale=scale.squeeze(-2), var=var.float(),
                unit=unit)


def build(tmp_path, monkeypatch, mod, unit="head", keep=1.0, step=(0.01, 0.01), tailstep=1.0, rownorm=False,
          tail=None):
    """One instance of `mod`; both modules read the same assets file so their objects are comparable."""
    assets = tmp_path / "assets.pt"
    torch.save(assets_dict(basis_store(), unit), assets)
    env = dict(KVH_ASSETS=str(assets), KVH_KEEP=str(keep), KVH_STEP_K=str(step[0]), KVH_STEP_V=str(step[1]),
               KVH_TAILSTEP=str(tailstep), KVH_ROWNORM="1" if rownorm else "0")
    if tail is not None:
        env["KVH_TAIL"] = str(tail)
    else:
        monkeypatch.delenv("KVH_TAIL", raising=False)  # a previous build in the same test may have set it
    for k, val in env.items():
        monkeypatch.setenv(k, val)
    return mod.KVCompressor(None, None)


def make_kv(n=N, seed=0):
    """The harness layout: K post-RoPE and V, [1, heads, tokens, dim], bf16."""
    g = torch.Generator().manual_seed(seed)
    cos, sin = v10.rope_cos_sin(n, D, "cpu")
    kv = []
    for _ in range(L):
        out = []
        for _ in (0, 1):
            x = torch.randn(n, H, D, generator=g)
            mu = torch.randn(H, D, generator=g) * 2
            s = torch.rand(H, generator=g) * 2 + 0.5
            out.append(x * s[None, :, None] + mu[None])
        kv.append((v10.rope(out[0], cos, sin).transpose(0, 1)[None].bfloat16(),
                   out[1].transpose(0, 1)[None].bfloat16()))
    return kv


def pattern_scores(n=N, first=82):
    """Score 1 on the first `first` body tokens, 0 elsewhere; _select adds inf on the tail."""
    S = torch.zeros(L, H, n)
    S[:, :, SINK:SINK + first] = 1.0
    return S


def mask_of(obj, nbody):
    return v16.unpack_mask(obj["mask"], L * H, nbody).view(L, H, nbody)


def kept_row_error(out, kv, mask):
    """Relative error over exactly the rows the mask says were kept, at their original positions."""
    num = den = 0.0
    for l in range(L):
        for h in range(H):
            pos = SINK + mask[l, h].nonzero().squeeze(1)
            cnt = int(pos.numel())
            for j, t in ((0, kv[l][0]), (1, kv[l][1])):
                rec = out[l][j][0, h, SINK:SINK + cnt].float()
                ref = t[0, h, pos].float()
                num += (rec - ref).pow(2).sum()
                den += ref.pow(2).sum()
    return float(num / den)


def same(a, b, path=""):
    """Objects equal in key order, dtype, shape and value (torch.save bytes follow from this)."""
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape, path
        assert torch.equal(a, b), path
    elif isinstance(a, dict):
        assert list(a) == list(b), path
        for k in a:
            same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    else:
        assert a == b and type(a) is type(b), f"{path}: {a!r} != {b!r}"


@pytest.mark.parametrize("unit", ["head", "layer"])
@pytest.mark.parametrize("tail", [None, 128])
def test_unset_and_128_are_bit_identical_to_v10(tmp_path, monkeypatch, unit, tail):
    kv = make_kv(seed=0)
    a = build(tmp_path, monkeypatch, v10, unit=unit, keep=0.3, step=(0.01, 0.01), tailstep=0.5)
    b = build(tmp_path, monkeypatch, v16, unit=unit, keep=0.3, step=(0.01, 0.01), tailstep=0.5, tail=tail)
    a.seen = {l: pattern_scores()[l] for l in range(L)}
    b.seen = {l: pattern_scores()[l] for l in range(L)}
    oa, ob = a.compress(kv, None, {}), b.compress(kv, None, {})
    same(oa, ob)
    ba, bb = io.BytesIO(), io.BytesIO()
    torch.save(oa, ba)
    torch.save(ob, bb)
    assert ba.getvalue() == bb.getvalue()
    da, db = a.decompress(oa), b.decompress(ob)
    for x, y in zip(da, db):
        for i in range(3):
            assert torch.equal(x[i], y[i])
    # The object carries ntail, so either module decodes either object without the env var.
    for x, y in zip(v16.KVCompressor(None, None).decompress(oa), da):
        for i in range(3):
            assert torch.equal(x[i], y[i])


def test_tail_floor_and_free_budget(tmp_path, monkeypatch):
    """keep .05 on a cache where the 128-token floor eats the whole budget; 64 and 32 leave free slots."""
    n, keep, first = 2002, 0.05, 400
    nbody = n - SINK
    kv = make_kv(n=n, seed=1)
    total = L * H * nbody
    got = {}
    for tail in (128, 64, 32):
        comp = build(tmp_path, monkeypatch, v16, keep=keep, step=(0.05, 0.05), tail=tail)
        comp.seen = {l: pattern_scores(n=n, first=first)[l] for l in range(L)}
        obj = comp.compress(kv, None, {})
        mask = mask_of(obj, nbody)
        forced = int(mask[:, :, nbody - tail:].sum())
        kept = int(mask.sum())
        assert obj["ntail"] == tail
        assert forced == L * H * tail, (tail, forced)
        assert mask[:, :, nbody - tail:].all()
        assert kept == max(round(keep * total), L * H * tail), (tail, kept)
        # every free slot comes from the scored block and nothing from the unscored middle
        assert int(mask[:, :, :first].sum()) == kept - forced
        assert not mask[:, :, first:nbody - tail].any()
        out = comp.decompress(obj)
        for l in range(L):
            assert out[l][0].shape == (1, H, n, D) and out[l][1].shape == (1, H, n, D)
            for h in range(H):
                cnt = int(mask[l, h].sum())
                assert int(out[l][2][0, h].sum()) == SINK + cnt
                assert out[l][2][0, h, :SINK + cnt].all()
        assert kept_row_error(out, kv, mask) < 1e-2
        got[tail] = (kept, forced, kept - forced)
    assert got[128][2] == 0, got[128]  # the floor alone is the whole budget: only tail rows survive
    assert got[64][2] > 0 and got[32][2] > got[64][2]
    print("tail: (kept, forced tail rows, free slots)", got)


def test_tail_zero_keeps_sinks_and_a_non_empty_mask(tmp_path, monkeypatch):
    n, nbody = N, N - SINK
    kv = make_kv(seed=2)
    comp = build(tmp_path, monkeypatch, v16, keep=0.3, step=(0.05, 0.05), tail=0)
    comp.seen = {l: pattern_scores(first=142)[l] for l in range(L)}  # 852 scored slots for a 540-slot budget
    obj = comp.compress(kv, None, {})
    mask = mask_of(obj, nbody)
    assert obj["ntail"] == 0
    assert int(mask.sum()) == round(0.3 * L * H * nbody) > 0
    assert not mask[:, :, nbody - 128:].any()  # no forced last tokens at all
    out = comp.decompress(obj)
    for l in range(L):
        for j in (0, 1):
            assert torch.isfinite(out[l][j]).all()
            ref = kv[l][j][0, :, :SINK].float()
            assert (out[l][j][0, :, :SINK].float() - ref).pow(2).sum() / ref.pow(2).sum() < 1e-2
    assert kept_row_error(out, kv, mask) < 1e-2


def test_a_budget_that_keeps_nothing_is_refused(tmp_path, monkeypatch):
    kv = make_kv(seed=3)
    comp = build(tmp_path, monkeypatch, v16, keep=0.0, tail=0)
    comp.seen = {l: pattern_scores()[l] for l in range(L)}
    with pytest.raises(ValueError, match="refuses a budget that keeps no body row"):
        comp.compress(kv, None, {})
    # keep 0 with a forced tail is still v10's behaviour: the tail rows are kept
    comp = build(tmp_path, monkeypatch, v16, keep=0.0, tail=32)
    comp.seen = {l: pattern_scores()[l] for l in range(L)}
    assert int(mask_of(comp.compress(kv, None, {}), N - SINK).sum()) == L * H * 32


@pytest.mark.parametrize("raw", ["-1", "1.5", "abc", ""])
def test_kv_tail_rejects_non_integers(tmp_path, monkeypatch, raw):
    if raw == "":
        assert build(tmp_path, monkeypatch, v16, tail=raw).tail == 128  # unset is v10's default, not an error
        return
    with pytest.raises(ValueError, match="whole number of tokens"):
        build(tmp_path, monkeypatch, v16, tail=raw)


@pytest.mark.parametrize("n,tail", [(2, 0), (2, 4096), (6, 3), (30, 27), (30, 0)])
def test_short_context_is_safe(tmp_path, monkeypatch, n, tail):
    nbody = max(n - SINK, 0)
    kv = make_kv(n=n, seed=4)
    comp = build(tmp_path, monkeypatch, v16, keep=0.5, step=(0.05, 0.05), tail=tail)
    comp.seen = {l: torch.randn(H, n) for l in range(L)}
    obj = comp.compress(kv, None, {})
    out = comp.decompress(obj)
    assert obj["ntail"] == min(tail, nbody)
    for l in range(L):
        assert out[l][0].shape == (1, H, n, D) and out[l][2].shape == (1, H, n)
        for j in (0, 1):
            assert torch.isfinite(out[l][j]).all()
        assert int(out[l][2].sum()) >= SINK * H


def test_explicit_tail_at_or_over_the_body_is_refused(tmp_path, monkeypatch):
    """An explicit KVH_TAIL >= nbody would force every slot; the unset default keeps v10's min(TAIL, nbody)."""
    kv = make_kv(seed=6)
    nbody = N - SINK
    for tail in (nbody, nbody + 1, 4096):
        comp = build(tmp_path, monkeypatch, v16, keep=0.5, tail=tail)
        comp.seen = {l: pattern_scores()[l] for l in range(L)}
        with pytest.raises(ValueError, match="not smaller than this cache's"):
            comp.compress(kv, None, {})
    # one token below the body is legal, and then the whole body is tail rows
    comp = build(tmp_path, monkeypatch, v16, keep=0.5, tail=nbody - 1)
    comp.seen = {l: pattern_scores()[l] for l in range(L)}
    obj = comp.compress(kv, None, {})
    assert obj["ntail"] == nbody - 1
    assert int(mask_of(obj, nbody).sum()) == L * H * (nbody - 1)
    # the default path is unchanged: a 30-token cache saturates at min(TAIL, nbody) without an error
    kv30 = make_kv(n=30, seed=7)
    comp = build(tmp_path, monkeypatch, v16, keep=0.5, step=(0.05, 0.05))
    comp.seen = {l: torch.randn(H, 30) for l in range(L)}
    assert comp.compress(kv30, None, {})["ntail"] == min(v16.TAIL, 30 - SINK)


def test_tailstep_stays_a_step_multiplier(tmp_path, monkeypatch):
    n, nbody = N, N - SINK
    kv = make_kv(seed=5)
    comp = build(tmp_path, monkeypatch, v16, keep=1.0, step=(0.05, 0.05), tailstep=0.5, tail=32)
    comp.seen = {l: pattern_scores()[l] for l in range(L)}
    o32 = comp.compress(kv, None, {})
    comp = build(tmp_path, monkeypatch, v16, keep=1.0, step=(0.05, 0.05), tailstep=0.5, tail=64)
    comp.seen = {l: pattern_scores()[l] for l in range(L)}
    o64 = comp.compress(kv, None, {})
    # the count moves, the step header does not: tailstep is still a multiplier, not a length
    assert o32["ntail"] == 32 and o64["ntail"] == 64
    assert torch.equal(o32["steps"], o64["steps"])
    body, tail = [], []
    for obj in (o32, o64):
        mask = mask_of(obj, nbody)
        out = comp.decompress(obj)
        for l in range(L):
            for h in range(H):
                pos = SINK + mask[l, h].nonzero().squeeze(1)
                for j, t in ((0, kv[l][0]), (1, kv[l][1])):
                    rec = out[l][j][0, h, SINK:SINK + pos.numel()].float()
                    ref = t[0, h, pos].float()
                    e = (rec - ref).pow(2).sum(1) / ref.pow(2).sum(1).clamp_min(1e-9)
                    body.append(e[:pos.numel() - obj["ntail"]])
                    tail.append(e[pos.numel() - obj["ntail"]:])
    assert float(torch.cat(tail).mean()) < 0.6 * float(torch.cat(body).mean())
