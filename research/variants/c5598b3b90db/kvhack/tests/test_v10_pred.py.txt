import io
import os
import subprocess
import sys

import pytest
import torch

from test_pack_v10 import load, pack, v10
from test_v10_golden import make_kv, ref, same
from tools import dpcm_probe as probe
from tools import fit_pred


L, H, D, N, TAIL = 2, 3, 8, 257, 8


def serialize(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setattr(v10, "TAIL", TAIL)
    monkeypatch.setattr(ref, "TAIL", TAIL)
    shape = (L, 2, H, D)
    basis = torch.eye(D).expand(*shape, D)
    var = torch.tensor([1., .0001, .04, 1., 1., 1., 1., 1.]).expand(shape)
    klt, kvzap = tmp_path / "klt.pt", tmp_path / "kvzap.pt"
    torch.save({"head_all": (basis, var)}, klt)
    scorer = dict(w=torch.ones(L, H, D), b=torch.zeros(L, H))
    torch.save(scorer, kvzap)
    selector = probe.KVzapSelection(scorer)
    deployed, var = probe.vq.basis_from_store(klt, "cpu")

    def sample(seed):
        g = torch.Generator().manual_seed(seed)
        kv = make_kv(N, seed=seed, l=L, h=H, d=D)
        scores = {l: torch.randn(H, N, generator=g) for l in range(L)}
        selector.seen = scores.copy()
        return kv, scores, probe.selected_coefficients(kv, selector, deployed)

    training = [sample(seed)[2] for seed in range(6)]

    def collect(klt_path, scorer_path, count, include_long, start):
        assert (klt_path, scorer_path, count, include_long) == (klt, kvzap, 6, False)
        return training, var, "", ""

    monkeypatch.setattr(probe, "collect_wikitext", collect)
    paths = ["--klt", str(klt), "--kvzap", str(kvzap)]
    settings = [f"KVH_TAIL={TAIL}", "KVH_KEEP=0.2", "KVH_STEP_K=1.6", "KVH_STEP_V=1.5"]

    def packed(name, extra, overrides=()):
        dst = tmp_path / name
        pack.main([*paths, "--unit", "head", "--fit", "all", "--out-dir", str(dst),
                   *extra, *settings, *overrides])
        return load(dst / "compress.py", name)

    return paths, packed, sample(101), var


def compress(comp, kv, scores):
    comp.seen = scores.copy()
    return comp.compress(kv, None, {})


def test_pred_zero_archive_bytes(case, tmp_path, monkeypatch):
    _, packed, (kv, scores, _), _ = case
    mod = packed("plain", [], ["KVH_PRED=0"])
    for key, val in dict(ASSETS=tmp_path / "plain/assets.pt", KEEP=.2, STEP_K=1.6, STEP_V=1.5,
                         TAILSTEP=.5, ROWNORM=0, LOG="").items():
        monkeypatch.setenv("KVH_" + key, str(val))
    before = compress(ref.KVCompressor(None, None), kv, scores)
    after = compress(mod.KVCompressor(None, None), kv, scores)
    assert "pred" not in after
    assert serialize(after) == serialize(before)


def oracle(seg, var, pred):
    history, blocks, symbols, groups = {}, {}, {}, {}
    mse = torch.zeros(2, dtype=torch.double)
    scalars = torch.zeros(2, dtype=torch.long)
    for l, layer in enumerate(seg.layers):
        for index, kind in enumerate(pred["order"]):
            j = "KV".index(kind)
            for h, row in enumerate(layer):
                key = (l, j, h)
                sources = [(l, 1 - j, h)] if index else []
                sources.extend((l, j, i) for i in range(h))
                if l and pred["previous"]:
                    sources.append((l - 1, j, h))
                p = torch.zeros_like(row.y[j])
                if sources:
                    blocks_in = []
                    for src in sources:
                        pos, values = history[src]
                        ix = torch.searchsorted(pos, row.pos).clamp_max(len(pos) - 1)
                        present = (pos[ix] == row.pos)[:, None]
                        blocks_in.extend([values[ix][:, pred["cols"][src]] * present, present.float()])
                    x = torch.cat([*blocks_in, torch.ones(len(p), 1)], dim=1)
                    p[:, pred["cols"][key]] = x @ pred["weights"][key].float()
                width = torch.where(row.pos < seg.length - TAIL, probe.STEPS[j], probe.STEPS[j] / 2)[:, None]
                spread_bin = (2 * (var[key].double().sqrt() / width).log2()).round().long()
                live = spread_bin >= -4
                q = ((row.y[j] - p) / width).round().clamp(-32767, 32767)
                decoded = torch.where(live, p + q * width, 0.)
                history[key] = row.pos, decoded
                symbols[key] = q[live].short()
                groups[key] = (spread_bin.clamp(-4, 20) + 4 + 25 * j)[live].byte()
                blocks[key] = decoded
                mse[j] += (decoded - row.y[j]).square().double().sum()
                scalars[j] += decoded.numel()
    keys = sorted(blocks)
    return blocks, torch.cat([symbols[k] for k in keys]), torch.cat([groups[k] for k in keys]), mse / scalars


@pytest.mark.parametrize(("order", "previous"), [("VK", False), ("VK", True), ("KV", False), ("KV", True)])
def test_joint_codec_and_probe_match_oracle(case, tmp_path, monkeypatch, order, previous):
    paths, packed, (kv, scores, seg), var = case
    weights = tmp_path / "weights.pt"
    mode = "previous" if previous else "independent"
    fit_pred.main([*paths, "--order", order, "--layers", mode, "--out", str(weights)])
    pred = torch.load(weights, weights_only=True)["variants"][mode]
    assert all(w.dtype == torch.float16 for w in pred["weights"].values())
    assert all(1 not in cols and 2 in cols for cols in pred["cols"].values())
    flags = ["--pred", str(weights)] + (["--pred-previous-layer"] if previous else [])
    mod = packed("predictive", flags)
    enc, dec = mod.KVCompressor(None, None), mod.KVCompressor(None, None)
    blocks, symbols, groups, mse = oracle(seg, var, pred)
    feedback = {}
    remember = mod.PredState.remember

    def capture(state, key, pos, coeff):
        feedback[key] = coeff.clone()
        remember(state, key, pos, coeff)

    monkeypatch.setattr(mod.PredState, "remember", capture)
    obj = compress(enc, kv, scores)
    same(blocks, feedback)
    feedback.clear()
    assert obj["pred"] == (order, previous)
    assert torch.equal(mod.rans_decode(obj["rans"], groups), symbols)
    plain = compress(packed("control", []).KVCompressor(None, None), kv, scores)
    same({k: v for k, v in obj.items() if k not in ("rans", "pred")},
         {k: v for k, v in plain.items() if k != "rans"})
    output = dec.decompress(torch.load(io.BytesIO(serialize(obj)), weights_only=True))
    same(blocks, feedback)
    trig = mod.rope_cos_sin(N, D, "cpu")
    for l, layer in enumerate(seg.layers):
        for j in range(2):
            for h, row in enumerate(layer):
                y = blocks[l, j, h]
                assert (y[:, 1] == 0).all() and (y[row.pos < N - TAIL, 2] == 0).all()
                raw = y * obj["s"][l, j, h].float() + obj["mu"][l, j, h].float()
                if j == 0:
                    raw = mod.rope(raw, *(t[row.pos, 0] for t in trig))
                assert torch.equal(output[l][j][0, h, mod.SINK:mod.SINK + len(y)], raw.bfloat16())
    report = probe.measure_joint(seg, var, {"joint": pred})
    for j, kind in enumerate("KV"):
        metric = report["methods"]["joint"][kind]
        assert metric["mse"] == pytest.approx(mse[j].item(), rel=1e-12)
        selected = groups.long() // 25 == j
        idx = (groups[selected].long() % 25) * 256 + symbols[selected].long() + 127
        hist = idx.bincount(minlength=25 * 256).reshape(25, 256)
        assert metric["bits"] == pytest.approx(probe.vq.entropy_bits(hist).sum().item())


def test_standalone_and_grid_aligned_prediction_mse(case, tmp_path):
    paths, packed, (kv, scores, seg), var = case
    weights = tmp_path / "weights.pt"
    fit_pred.main([*paths, "--layers", "independent", "--out", str(weights)])
    bundle = torch.load(weights, weights_only=True)
    pred = bundle["variants"]["independent"]
    # A nonzero bias of five K steps or two V steps leaves the scalar grid in place.
    for (_, j, _), w in pred["weights"].items():
        w.zero_()
        w[-1] = (8., 3.)[j]
    torch.save(bundle, weights)
    mod = packed("isolated", ["--pred", str(weights)])
    dst = tmp_path / "isolated"
    torch.save((kv, scores), dst / "input.pt")
    env = dict(os.environ, KVH_PRED="0", KVH_ASSETS="missing", PYTHONDONTWRITEBYTECODE="1")
    bootstrap = """
import importlib.util, torch
spec = importlib.util.spec_from_file_location('candidate', 'compress.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
codec = mod.KVCompressor(None, None)
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", bootstrap + """
kv, codec.seen = torch.load('input.pt', weights_only=True)
torch.save(codec.compress(kv, None, {}), 'archive.pt')
"""], check=True, cwd=dst, env=env)
    subprocess.run([sys.executable, "-I", "-B", "-c", bootstrap + """
torch.save(codec.decompress(torch.load('archive.pt', weights_only=True)), 'restored.pt')
"""], check=True, cwd=dst, env=env)
    archive = torch.load(dst / "archive.pt", weights_only=True)
    assert archive["pred"] == ("VK", False)
    _, symbols, groups, mse = oracle(seg, var, pred)
    assert torch.equal(mod.rans_decode(archive["rans"], groups), symbols)
    control = packed("baseline", []).KVCompressor(None, None)
    plain = compress(control, kv, scores)
    same(control.decompress(plain), torch.load(dst / "restored.pt", weights_only=True))
    assert not torch.equal(mod.rans_decode(plain["rans"], groups), symbols)
    report = probe.measure_joint(seg, var, {})
    for j, kind in enumerate("KV"):
        assert mse[j].item() == pytest.approx(report["methods"]["baseline"][kind]["mse"], abs=1e-7)


def test_joint_gate_scores_whole_orders():
    def metrics(k, v, mse=1.):
        return {kind: dict(bits=b, mse=mse, scalars=50) for kind, b in zip("KV", (k, v))}

    methods = dict(baseline=metrics(50, 50), VK_independent=metrics(40, 50),
                   KV_independent=metrics(52, 39), VK_previous=metrics(30, 30, 1.0000001),
                   KV_previous=metrics(30, 30))
    sizes = dict(VK_independent=[4, 4], KV_independent=[4, 4], VK_previous=[12, 12],
                 KV_previous=[probe.CAP - 12, 12])
    summary = probe.summarize([dict(methods=methods)], sizes, joint=True)
    assert len(summary["candidates"]) == 4
    assert [r["K"] for r in summary["candidates"] if r["qualifies"]] == ["VK_independent"]
    assert summary["qualifying_pair"]["weight_bytes"] == 8
    assert all(r["K"] == r["V"] for r in summary["candidates"])


def test_v_first_preserves_v10_side_streams(case, tmp_path):
    paths, packed, (kv, scores, _), _ = case
    weights = tmp_path / "weights.pt"
    fit_pred.main([*paths, "--out", str(weights)])
    bundle = torch.load(weights, weights_only=True)
    for w in bundle["variants"]["previous"]["weights"].values():
        w.zero_()
    torch.save(bundle, weights)
    settings = ["KVH_ROWNORM=1", "KVH_NORM_K=row", "KVH_TIERS=.3:.8:1.4", "KVH_RND=.3", "KVH_SHRINK=auto"]
    pred = packed("prev", ["--pred", str(weights), "--pred-previous-layer"], settings).KVCompressor(None, None)
    plain = packed("control", [], settings).KVCompressor(None, None)
    for n in (N, v10.SINK):
        sample = [(k[:, :, :n], v[:, :, :n]) for k, v in kv]
        seen = {l: s[:, :n] for l, s in scores.items()}
        before, after = (compress(codec, sample, seen) for codec in (plain, pred))
        assert after["pred"] == ("VK", True)
        same(before, {k: v for k, v in after.items() if k != "pred"})
        same(plain.decompress(before), pred.decompress(after))
