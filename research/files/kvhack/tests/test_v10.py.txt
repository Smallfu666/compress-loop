"""CPU contract for solutions/v10.py: python -m pytest tests/test_v10.py -q"""
import io
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "solutions"))  # where v10 looks for its codec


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

L, H, D, N = 3, 2, 16, 302
SINK, TAIL = 2, 8


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(v10, "SINK", SINK)
    monkeypatch.setattr(v10, "TAIL", TAIL)
    for k in ("KVH_KEEP", "KVH_STEP_K", "KVH_STEP_V", "KVH_TAILSTEP", "KVH_ROWNORM",
              "KVH_ASSETS", "KVH_LOG"):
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
    """The packed format: the fitted basis as int8 plus one scale per column, and the same variance."""
    basis, var = store[f"{'head' if unit == 'head' else 'lay'}_{fit}"]
    scale = basis.float().abs().amax(-2, keepdim=True).clamp_min(1e-30) / 127
    q = (basis.float() / scale).round().clamp(-127, 127).to(torch.int8)
    return dict(w=torch.zeros(L, H, 8), b=torch.zeros(L, H), q=q, scale=scale.squeeze(-2), var=var.float(),
                unit=unit)


def build(tmp_path, monkeypatch, unit="head", keep=1.0, step=(0.01, 0.01), tailstep=1.0, rownorm=False, store=None):
    assets = tmp_path / "assets.pt"
    torch.save(assets_dict(store or basis_store(), unit), assets)
    env = dict(KVH_ASSETS=str(assets), KVH_KEEP=str(keep),
               KVH_STEP_K=str(step[0]), KVH_STEP_V=str(step[1]), KVH_TAILSTEP=str(tailstep),
               KVH_ROWNORM="1" if rownorm else "0")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return v10.KVCompressor(None, None)


def make_kv(n=N, seed=0, rowscale=None):
    """The harness layout: K post-RoPE and V, [1, heads, tokens, dim], bf16."""
    g = torch.Generator().manual_seed(seed)
    cos, sin = v10.rope_cos_sin(n, D, "cpu")
    kv = []
    for _ in range(L):
        out = []
        for _ in (0, 1):
            x = torch.randn(n, H, D, generator=g)
            if rowscale is not None:
                x = x * rowscale(n, g)[:, None, None]
            mu = torch.randn(H, D, generator=g) * 2
            s = torch.rand(H, generator=g) * 2 + 0.5
            out.append(x * s[None, :, None] + mu[None])
        kv.append((v10.rope(out[0], cos, sin).transpose(0, 1)[None].bfloat16(),
                   out[1].transpose(0, 1)[None].bfloat16()))
    return kv


def pattern_scores(first=82, n=N):
    """One score for the tokens we want kept: the first `first` body tokens and the tail."""
    S = torch.zeros(L, H, n)
    for l in range(L):
        for h in range(H):
            S[l, h, SINK:SINK + first] = 1.0
            S[l, h, n - TAIL:] = 1.0
    return S


def kept_positions(first=82, n=N):
    return torch.cat([torch.arange(SINK, SINK + first), torch.arange(n - TAIL, n)])


def rel_err(out, kv):
    num = den = 0.0
    for o, (k, v) in zip(out, kv):
        num += (o[0].float() - k.float()).pow(2).sum() + (o[1].float() - v.float()).pow(2).sum()
        den += k.float().pow(2).sum() + v.float().pow(2).sum()
    return float(num / den)


def kept_error(out, kv, pos):
    num = den = 0.0
    for o, (k, v) in zip(out, kv):
        for h in range(H):
            cnt = int(o[2][0, h].sum()) - SINK
            for j, t in ((0, k), (1, v)):
                rec = o[j][0, h, SINK:SINK + cnt].float()
                ref = t[0, h, pos].float()
                num += (rec - ref).pow(2).sum()
                den += ref.pow(2).sum()
    return float(num / den)


def row_errors(out, kv, pos, tail=TAIL):
    """Per-row relative error, split into body rows and tail rows (the tail is always the last kept rows)."""
    body, tl = [], []
    for o, (k, v) in zip(out, kv):
        for h in range(H):
            cnt = int(o[2][0, h].sum()) - SINK
            for j, t in ((0, k), (1, v)):
                rec = o[j][0, h, SINK:SINK + cnt].float()
                ref = t[0, h, pos].float()
                e = (rec - ref).pow(2).sum(1) / ref.pow(2).sum(1).clamp_min(1e-9)
                body.append(e[:cnt - tail])
                tl.append(e[cnt - tail:])
    return torch.cat(body), torch.cat(tl)


@pytest.mark.parametrize("unit", ["head", "layer"])
def test_keep_all_restores(tmp_path, monkeypatch, unit):
    comp = build(tmp_path, monkeypatch, unit=unit, keep=1.0, step=(0.01, 0.01))
    kv = make_kv()
    comp.seen = {l: torch.randn(H, N) for l in range(L)}
    out = comp.decompress(comp.compress(kv, None, {}))
    assert len(out) == L and out[0][0].shape == (1, H, N, D) and out[0][1].shape == (1, H, N, D)
    assert out[0][2].all()
    assert rel_err(out, kv) < 1e-2


@pytest.mark.parametrize("unit", ["head", "layer"])
def test_keep_fraction_and_kept_rows(tmp_path, monkeypatch, unit):
    comp = build(tmp_path, monkeypatch, unit=unit, keep=0.3, step=(0.01, 0.01))
    kv = make_kv(seed=1)
    comp.seen = {l: pattern_scores()[l] for l in range(L)}
    out = comp.decompress(comp.compress(kv, None, {}))
    # 0.3 of 6 * 300 head slots is 540, i.e. 90 per head; a layer keeps the same 90 tokens in all its heads
    assert int(out[0][2].sum()) == (SINK + 90) * H
    assert out[0][2][0, 0, :SINK + 90].all() and not out[0][2][0, 0, SINK + 90:].any()
    if unit == "layer":
        assert torch.equal(out[0][2][0, 0], out[0][2][0, 1])
    assert kept_error(out, kv, kept_positions()) < 1e-2


def test_rope_positions_survive_packing(tmp_path, monkeypatch):
    # The same pre-RoPE key at every position: after compression the packed row at slot i must be the rotation
    # of that key at the *original* position, which is what a wrong (slot-based) position would break.
    comp = build(tmp_path, monkeypatch, keep=0.3, step=(0.01, 0.01))
    g = torch.Generator().manual_seed(3)
    k0 = torch.randn(L, H, D, generator=g)
    cos, sin = v10.rope_cos_sin(N, D, "cpu")
    expect = torch.stack([torch.stack([v10.rope(k0[l, h].view(1, 1, D), cos, sin)[:, 0] for h in range(H)])
                          for l in range(L)])  # [layers, heads, tokens, dim]
    kv = [(expect[l][None].bfloat16(), torch.zeros(1, H, N, D, dtype=torch.bfloat16))
          for l in range(L)]
    comp.seen = {l: pattern_scores()[l] for l in range(L)}
    out = comp.decompress(comp.compress(kv, None, {}))
    pos = kept_positions()
    slot = SINK + torch.arange(pos.numel())  # where the rows land, and so the position a slot-based RoPE would use
    for l in range(L):
        for h in range(H):
            got = out[l][0][0, h, SINK:SINK + pos.numel()].float()
            assert (got - expect[l, h, pos]).abs().max() < 3e-2, (l, h)
            # control: the tail rows are packed 200-odd positions early, so slot-based rotation is far off
            assert (got - expect[l, h, slot]).abs().max() > 0.2, (l, h)


def test_rownorm_and_tailstep(tmp_path, monkeypatch):
    def scale(n, g):
        return torch.exp(torch.randn(n, generator=g) * 1.5)

    kv = make_kv(seed=2, rowscale=scale)
    pos = kept_positions(first=142)  # 0.5 of 1800 slots: 142 body tokens plus the 8 tail tokens
    got = {}
    for rn in (False, True):
        comp = build(tmp_path, monkeypatch, keep=0.5, step=(0.05, 0.05), tailstep=0.5, rownorm=rn)
        comp.seen = {l: pattern_scores(first=142)[l] for l in range(L)}
        obj = comp.compress(kv, None, {})
        out = comp.decompress(obj)
        assert (obj["rn"] is not None) == rn
        got[rn] = row_errors(out, kv, pos)
    body, tail = got[True]
    assert tail.mean() < 0.5 * body.mean(), (float(tail.mean()), float(body.mean()))
    worst = lambda e: float(torch.cat(e).max())
    assert worst(got[True]) < 0.2 * worst(got[False])


def test_torch_save_roundtrip(tmp_path, monkeypatch):
    comp = build(tmp_path, monkeypatch, unit="layer", keep=0.3, step=(0.02, 0.02), tailstep=0.5, rownorm=True)
    kv = make_kv(seed=4)
    comp.seen = {l: pattern_scores()[l] for l in range(L)}
    obj = comp.compress(kv, None, {})
    buf = io.BytesIO()
    torch.save(obj, buf)
    again = torch.load(io.BytesIO(buf.getvalue()), weights_only=False)
    a, b = comp.decompress(obj), comp.decompress(again)
    for x, y in zip(a, b):
        for i in range(3):
            assert torch.equal(x[i], y[i])


def make_kv_from_basis(store, seed=7):
    g = torch.Generator().manual_seed(seed)
    cos, sin = v10.rope_cos_sin(N, D, "cpu")
    hb, hv = store["head_all"]
    kv = []
    for l in range(L):
        out = []
        for j in (0, 1):
            x = torch.zeros(N, H, D)
            for h in range(H):
                x[:, h] = (torch.randn(N, D, generator=g) * hv[l, j, h].sqrt()) @ hb[l, j, h].float().T
            out.append(x + torch.randn(H, D, generator=g)[None])
        kv.append((v10.rope(out[0], cos, sin).transpose(0, 1)[None].bfloat16(),
                   out[1].transpose(0, 1)[None].bfloat16()))
    return kv


def test_columns_below_the_step_are_not_coded(tmp_path, monkeypatch):
    store = basis_store()
    for k in ("head_all", "head_kept"):
        b, v = store[k]
        v[..., D // 2:] = 1e-12  # spread ~1e-6 against a step of 1e-2: rounding to zero is exact enough
        store[k] = (b, v)
    seen = {}

    class Rec:
        def encode(self, sym, grp, ngroups, streams=0):
            seen["n"], seen["grp"], seen["ngroups"] = int(sym.numel()), grp.clone(), ngroups
            return dict(sym=sym.clone())

        def decode(self, obj, grp):
            return obj["sym"]

    monkeypatch.setattr(v10, "tcoder", Rec())
    comp = build(tmp_path, monkeypatch, keep=1.0, step=(0.01, 0.01), store=store)
    kv = make_kv_from_basis(store)
    comp.seen = {l: torch.randn(H, N) for l in range(L)}
    out = comp.decompress(comp.compress(kv, None, {}))
    rows = (N - SINK) * L * 2 * H  # every body row, both kinds, all heads
    assert seen["ngroups"] == 50
    assert seen["n"] == rows * (D // 2), seen["n"]
    per_kind = (N - SINK) * H * (D // 2)  # one layer's K block, the V block follows it
    assert int(seen["grp"][:per_kind].max()) <= 24 and int(seen["grp"][per_kind:2 * per_kind].min()) >= 25
    assert rel_err(out, kv) < 1e-2


def test_short_cache(tmp_path, monkeypatch):
    # n <= SINK has no body at all; a tail longer than the body makes every kept row a tail row.
    for n, keep in ((2, 0.5), (6, 0.5), (30, 1.0)):
        comp = build(tmp_path, monkeypatch, keep=keep, step=(0.05, 0.05))
        kv = make_kv(n=n)
        comp.seen = {l: torch.randn(H, n) for l in range(L)}
        out = comp.decompress(comp.compress(kv, None, {}))
        assert out[0][0].shape == (1, H, n, D) and out[0][2].shape == (1, H, n)
        assert int(out[0][2].sum()) >= SINK * H
        if n > 2 * SINK + TAIL:
            assert rel_err(out, kv) < 5e-2


def test_scores_come_from_observe_prefill(tmp_path, monkeypatch):
    comp = build(tmp_path, monkeypatch, keep=1.0)
    h = torch.randn(1, N, 8)
    for l in range(L):
        comp.observe_prefill(l, h, None, None, None)
    assert comp.seen[1].shape == (H, N)
    out = comp.decompress(comp.compress(make_kv(seed=5), None, {}))
    assert out[0][2].all()
    assert comp.seen == {}
    with pytest.raises(RuntimeError):
        comp.compress(make_kv(seed=5), None, {})
