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
def case(tmp_path, monkeypatch, request):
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
        if getattr(request, "param", None) == "correlated":
            trig = v10.rope_cos_sin(N, D, "cpu")
            kv = [(v10.rope(v[0].transpose(0, 1).float(), *trig).transpose(0, 1)[None].bfloat16(), v)
                  for _, v in kv]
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


def oracle(seg, var, pred, int_symbols=False):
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
                p = torch.zeros_like(row.y[j], dtype=torch.float64 if int_symbols else torch.float32)
                if sources:
                    blocks_in = []
                    for src in sources:
                        pos, values = history[src]
                        ix = torch.searchsorted(pos, row.pos).clamp_max(len(pos) - 1)
                        present = (pos[ix] == row.pos)[:, None]
                        blocks_in.extend([values[ix][:, pred["cols"][src]] * present, present.float()])
                    x = torch.cat([*blocks_in, torch.ones(len(p), 1)], dim=1)
                    p[:, pred["cols"][key]] = x.to(p.dtype) @ pred["weights"][key].to(p.dtype)
                width = torch.where(row.pos < seg.length - TAIL, probe.STEPS[j], probe.STEPS[j] / 2)[:, None]
                spread_bin = (2 * (var[key].double().sqrt() / width).log2()).round().long()
                live = spread_bin >= -4
                if int_symbols:
                    s = (row.y[j] / width).round().clamp(-32767, 32767)
                    decoded = torch.where(live, s * width, 0.)
                    q = s.long() - (p / width).round().long()
                else:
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


def standalone_roundtrip(dst, kv, scores):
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
    return torch.load(dst / "archive.pt", weights_only=True), torch.load(dst / "restored.pt", weights_only=True)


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
    archive, restored = standalone_roundtrip(tmp_path / "isolated", kv, scores)
    assert archive["pred"] == ("VK", False)
    _, symbols, groups, mse = oracle(seg, var, pred)
    assert torch.equal(mod.rans_decode(archive["rans"], groups), symbols)
    control = packed("baseline", []).KVCompressor(None, None)
    plain = compress(control, kv, scores)
    same(control.decompress(plain), restored)
    assert not torch.equal(mod.rans_decode(plain["rans"], groups), symbols)
    report = probe.measure_joint(seg, var, {})
    for j, kind in enumerate("KV"):
        assert mse[j].item() == pytest.approx(report["methods"]["baseline"][kind]["mse"], abs=1e-7)


@pytest.mark.parametrize("case", ["correlated"], indirect=True)
def test_int_symbols_standalone_matches_plain(case, tmp_path):
    paths, packed, (kv, scores, seg), var = case
    weights = tmp_path / "weights.pt"
    fit_pred.main([*paths, "--order", "VK", "--layers", "independent", "--out", str(weights)])
    mod = packed("integer", ["--pred", str(weights)], ["KVH_PRED=int"])
    archive, restored = standalone_roundtrip(tmp_path / "integer", kv, scores)
    plain = packed("plain", []).KVCompressor(None, None)
    control = compress(plain, kv, scores)
    expected = plain.decompress(control)
    same(expected, restored)
    for layer, other in zip(expected, restored):
        for a, b in zip(layer[:2], other[:2]):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert archive["pred"] == "int"
    pred = torch.load(weights, weights_only=True)["variants"]["independent"]
    _, residuals, groups, _ = oracle(seg, var, pred, int_symbols=True)
    assert torch.equal(mod.rans_decode(archive["rans"], groups), residuals)
    assert not torch.equal(mod.rans_decode(control["rans"], groups), residuals)
    assert len(serialize(archive)) <= len(serialize(control))


def test_int_prediction_rounds_near_half_steps():
    key = (0, 0, 0)
    weights = torch.tensor([[2**-12, 0, -(2**-12)], [2.5, 2.5, -2.5]], dtype=torch.float16)
    state = v10.PredState(1, dict(cols={key: torch.arange(3)}, weights={key: weights.double()}))
    features = torch.tensor([[2**-12, 1.]])
    r = state.predict_symbols(key, features, torch.empty(1, 3), torch.ones(1))
    assert r.tolist() == [[3, 2, -3]]


def test_int_wide_escapes_and_plain_settings(case, tmp_path):
    paths, packed, (kv, scores, _), _ = case
    weights = tmp_path / "weights.pt"
    fit_pred.main([*paths, "--layers", "independent", "--out", str(weights)])
    bundle = torch.load(weights, weights_only=True)
    for (_, j, _), w in bundle["variants"]["independent"]["weights"].items():
        w[-1] = (60000., -60000.)[j]
    torch.save(bundle, weights)
    for settings in (["KVH_STEP_K=0.010049", "KVH_TAILSTEP=.49996"],
                     ["KVH_ROWNORM=1", "KVH_NORM_K=row", "KVH_NORM_V=head", "KVH_TIERS=.3:.8:1.4",
                      "KVH_RND=.3", "KVH_SHRINK=auto"]):
        plain = packed("plain", [], settings).KVCompressor(None, None)
        pred = packed("integer", ["--pred", str(weights)], [*settings, "KVH_PRED=int"]).KVCompressor(None, None)
        control, archive = (compress(codec, kv, scores) for codec in (plain, pred))
        assert (archive["pred_wide"] > 32767).any() and (archive["pred_wide"] < -32768).any()
        assert (archive["rans"]["esc"] == -32768).any()
        same({k: v for k, v in control.items() if k != "rans"},
             {k: v for k, v in archive.items() if k not in ("rans", "pred", "pred_wide")})
        same(plain.decompress(control), pred.decompress(archive))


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
