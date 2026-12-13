"""CPU contract for v16's KVH_SELMODE=span: python -m pytest tests/test_v16_span.py -q"""
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "solutions"))


def _fake_tcoder():
    m = types.ModuleType("tcoder")
    m.encode = lambda sym, grp, ngroups, streams=0: dict(sym=sym.to(torch.int16).clone(), n=int(sym.numel()))
    m.decode = lambda obj, grp: obj["sym"].to(torch.int16)
    return m


try:
    import tcoder  # noqa: F401
except ImportError:
    sys.modules["tcoder"] = _fake_tcoder()

import solutions.v10 as v10  # noqa: E402
import solutions.v16span as v16  # noqa: E402

L, H, D, N = 4, 2, 16, 600
SINK, TAIL, SPAN, SEG = 2, 32, 8, 128


@pytest.fixture(autouse=True)
def small(monkeypatch):
    for mod in (v10, v16):
        monkeypatch.setattr(mod, "SINK", SINK)
        monkeypatch.setattr(mod, "TAIL", TAIL)
    for k in ("KVH_KEEP", "KVH_STEP_K", "KVH_STEP_V", "KVH_TAILSTEP", "KVH_ROWNORM", "KVH_ASSETS", "KVH_LOG",
              "KVH_SELMODE", "KVH_SPAN", "KVH_SPANSEG", "KVH_SPANAGG"):
        monkeypatch.delenv(k, raising=False)


def build(tmp_path, monkeypatch, keep=0.3, selmode="span", span=SPAN, spanseg=SEG, spanagg="all"):
    g = torch.Generator().manual_seed(0)
    var = (torch.linspace(3.0, 0.05, D) / torch.linspace(3.0, 0.05, D).mean()).repeat(L, 2, H, 1)
    q = (torch.randn(L, 2, H, D, D, generator=g) * 40).clamp(-127, 127).to(torch.int8)
    path = tmp_path / "assets.pt"
    torch.save(dict(w=torch.zeros(L, H, 8), b=torch.zeros(L, H), q=q,
                    scale=torch.full((L, 2, H, D), 0.01), var=var.clone(), unit="head"), path)
    for k, v in dict(KVH_ASSETS=str(path), KVH_KEEP=str(keep), KVH_SELMODE=selmode, KVH_SPAN=str(span),
                     KVH_SPANSEG=str(spanseg), KVH_SPANAGG=spanagg, KVH_STEP_K="0.01", KVH_STEP_V="0.01").items():
        monkeypatch.setenv(k, v)
    return v16.KVCompressor(None, None)


def scores(n=N, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(L, H, n, generator=g)


def make_kv(n=N, seed=0):
    g = torch.Generator().manual_seed(seed)
    cos, sin = v16.rope_cos_sin(n, D, "cpu")
    kv = []
    for _ in range(L):
        k = v16.rope(torch.randn(n, H, D, generator=g), cos, sin).transpose(0, 1)[None]
        v = torch.randn(n, H, D, generator=g).transpose(0, 1)[None]
        kv.append((k.bfloat16(), v.bfloat16()))
    return kv


def runs(row):
    p = row.nonzero().squeeze(1)
    if p.numel() == 0:
        return []
    brk = torch.cat([torch.tensor([True]), (p[1:] - p[:-1]) > 1])
    starts = brk.nonzero().squeeze(1)
    return torch.diff(torch.cat([starts, torch.tensor([p.numel()])])).tolist()


def test_span_is_one_contiguous_run_per_segment(tmp_path, monkeypatch):
    comp = build(tmp_path, monkeypatch, keep=0.02)  # below the forced floor: the mask is exactly the forced rows
    S = scores()
    nbody = N - SINK
    ncomp = nbody - TAIL
    nseg = -(-ncomp // SEG)
    mask = comp._select(S, SINK, nbody, TAIL)
    for l in range(L):
        for h in range(H):
            assert runs(mask[l, h, :ncomp]) == [SPAN] * nseg, (l, h)
            assert mask[l, h, ncomp:].all() and not mask[l, h, :ncomp].all()


def test_span_start_is_the_segment_peak_and_stays_inside(tmp_path, monkeypatch):
    comp = build(tmp_path, monkeypatch, keep=0.02)
    S = torch.zeros(L, H, N)
    # _select slices S at SINK, so the mask's index space is the body: put the peaks there, 2 tokens later in S
    S[..., SINK + 5] = 1.0  # a peak 5 tokens into segment 0, so the run [5, 13) fits and must start there
    S[..., SINK + 2 * SEG - 1] = 2.0  # a peak on segment 1's last token, so the run is pulled back to [SEG-8, SEG)
    mask = comp._select(S, SINK, N - SINK, TAIL)
    assert mask[0, 0, 5:13].all() and not mask[0, 0, 4] and not mask[0, 0, 13]
    assert mask[0, 0, 2 * SEG - SPAN:2 * SEG].all() and not mask[0, 0, 2 * SEG - SPAN - 1]


@pytest.mark.parametrize("keep", [0.3, 0.5])
def test_budget_is_shared_not_added(tmp_path, monkeypatch, keep):
    comp = build(tmp_path, monkeypatch, keep=keep)
    S = scores(seed=1)
    nbody = N - SINK
    mask = comp._select(S, SINK, nbody, TAIL)
    total = L * H * nbody
    assert int(mask.sum()) == int(round(keep * total))  # the span displaces rows, it does not add any


def test_keep_below_the_floor_keeps_the_forced_rows(tmp_path, monkeypatch):
    comp = build(tmp_path, monkeypatch, keep=0.001)
    nbody = N - SINK
    ncomp = nbody - TAIL
    nseg = -(-ncomp // SEG)
    mask = comp._select(scores(), SINK, nbody, TAIL)
    assert int(mask.sum()) == L * H * (TAIL + SPAN * nseg)


def test_selmode_top_is_v10_bit_for_bit(tmp_path, monkeypatch):
    comp = build(tmp_path, monkeypatch, keep=0.3, selmode="top")
    ref = v10.KVCompressor.__new__(v10.KVCompressor)  # v10's own _select, same scores, same budget
    ref.keep, ref.unit = comp.keep, comp.unit
    S = scores(seed=2)
    nbody = N - SINK
    assert torch.equal(comp._select(S, SINK, nbody, TAIL), ref._select(S, SINK, nbody, TAIL))


@pytest.mark.parametrize("spanagg", ["all", "layer"])
def test_roundtrip_keeps_the_span(tmp_path, monkeypatch, spanagg):
    comp = build(tmp_path, monkeypatch, keep=0.4, spanagg=spanagg)
    kv = make_kv(seed=3)
    comp.seen = {l: scores(seed=4)[l] for l in range(L)}
    out = comp.decompress(comp.compress(kv, None, {}))
    mask = comp._select(scores(seed=4), SINK, N - SINK, TAIL)
    # head units share one global budget, so each cell keeps its own count: check per cell, not per layer
    for l in range(L):
        for h in range(H):
            pos = SINK + mask[l, h].nonzero().squeeze(1)
            cnt = int(out[l][2][0, h].sum()) - SINK
            assert cnt == mask[l, h].sum(), (l, h)
            rec = out[l][0][0, h, SINK:SINK + cnt].float()
            ref = kv[l][0][0, h, pos].float()
            assert (rec - ref).pow(2).sum() / ref.pow(2).sum() < 2e-2, (l, h)


def test_bad_env_is_rejected(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        build(tmp_path, monkeypatch, selmode="topk")
    with pytest.raises(ValueError):
        build(tmp_path, monkeypatch, span=256, spanseg=128)
