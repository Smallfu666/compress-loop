"""CPU checks for the kept-row DPCM probe."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import dpcm_probe as probe


def test_held_out_ar_saving_at_high_rate(monkeypatch):
    rho, step, n, dim = 0.9, 0.05, 8192, 4
    monkeypatch.setattr(probe, "STEPS", (step, step))
    rng = np.random.default_rng(23)

    def draw():
        y = rng.standard_normal((n, 2, dim), dtype=np.float32)
        y[1:] *= math.sqrt(1 - rho**2)
        for i in range(1, n):
            y[i] += rho * y[i - 1]
        pos = torch.arange(4, n + 4)
        return probe.Segment(n + 4, [[probe.Head(pos, torch.from_numpy(y).transpose(0, 1).contiguous())]])

    weights, sizes = probe.fit([draw(), draw()])
    torch.testing.assert_close(weights[0, 0, 0, "ar"].float(), torch.full((dim,), rho), atol=.015, rtol=0)
    scored = probe.measure(draw(), torch.ones(1, 2, 1, dim), weights)
    expected = -0.5 * math.log2(1 - rho**2)
    for kind in "KV":
        base = scored["methods"]["baseline"][kind]
        for predictor in ("ar/native", "temporal_ridge/native", "ar/integer"):
            p = scored["methods"][predictor][kind]
            saving = (base["bits"] - p["bits"]) / p["scalars"]
            print(f"{kind} {predictor} saves {saving:.3f} bits/coefficient, high-rate prediction {expected:.3f}")
            assert saving == pytest.approx(expected, abs=.055)
            assert p["mse"] / base["mse"] == pytest.approx(1, abs=.035)
        assert scored["methods"]["ar/integer"][kind]["mse"] == base["mse"]
        assert scored["open_variance_ratio"]["ar"][kind][0] == pytest.approx(1 - rho**2, abs=.012)
    assert probe.summarize([scored], sizes)["qualifying_pair"] is not None


def test_feedback_skips_and_tail_grid(monkeypatch):
    monkeypatch.setattr(probe.v10, "TAIL", 2)
    y = torch.tensor([[.6, .9], [1.1, 1.2], [1.6, 2.3], [.9, .3], [.7, .6]])
    pos = torch.tensor([4, 7, 10, 18, 19])
    grid = probe.Grid(y, pos, 20, torch.tensor([1., .03]), 0, 1.)
    w = torch.tensor([[.65, .2], [-.1, .5]])
    q, decoded = probe.temporal_native(grid, w)
    prev = torch.zeros(2)
    for i in range(len(y)):
        p = prev @ w
        wanted = ((y[i] - p) / grid.width[i]).round()
        torch.testing.assert_close(q[i], wanted)
        prev = torch.where(grid.live[i], p + wanted * grid.width[i], 0)
        torch.testing.assert_close(decoded[i], prev)
    assert grid.live[:, 1].tolist() == [False] * 3 + [True] * 2
    open_p = torch.cat((torch.zeros_like(y[:1]), y[:-1])) @ w
    assert not torch.equal(decoded, grid.native(open_p)[1])

    extreme = probe.Grid(torch.tensor([[1.5], [-90000.], [90000.]]), pos[:3], 20, torch.ones(1), 0, 1.)
    q, same = extreme.integer(torch.tensor([[1.], [90000.], [-90000.]]))
    assert q.flatten().tolist() == [1, 1, -1]
    assert torch.equal(same, extreme.base)


def test_selection_transform_and_groups_match_v10(tmp_path, monkeypatch):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    v10 = probe.v10
    gen = torch.Generator().manual_seed(230)
    lcount, heads, n, d = 2, 2, 97, 8
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, head_dim=d, intermediate_size=48,
                      num_hidden_layers=lcount, num_attention_heads=4, num_key_value_heads=heads,
                      rope_parameters={"rope_type": "default", "rope_theta": 1e6})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(230)
        model = Qwen3ForCausalLM(cfg).eval().bfloat16()
    basis = torch.linalg.qr(torch.randn(lcount, 2, heads, d, d, generator=gen))[0].half()
    var = torch.logspace(-3, 1, d).repeat(lcount, 2, heads, 1)
    klt = tmp_path / "klt.pt"
    torch.save({"head_all": (basis, var)}, klt)
    scorer = dict(w=torch.randn(lcount, heads, cfg.hidden_size, generator=gen), b=torch.zeros(lcount, heads))
    q, scale = probe.vq.quantise(basis)
    path = tmp_path / "assets.pt"
    torch.save(dict(q=q, scale=scale, unit="head", var=var, **scorer), path)
    settings = dict(ASSETS=str(path), KEEP=".20", SCORE="kvzap", STEP_K="1.6", STEP_V="1.5", TAILSTEP=".5",
                    TIERS="", RND=".5", SHRINK="0", ROWNORM="0", NORM_K="0", NORM_V="0", DUMP="", LOG="")
    for key, value in settings.items():
        monkeypatch.setenv("KVH_" + key, value)
    monkeypatch.setattr(v10, "TAIL", 4)
    comp = v10.KVCompressor(None, None)
    selector = probe.KVzapSelection(scorer)
    deployed, var = probe.vq.basis_from_store(klt, "cpu")
    kv = []
    prefill = probe.vq.prefill

    def capture(*args):
        pair, queries = prefill(*args)
        kv.extend(pair)
        comp.seen.update(selector.seen)
        return pair, queries

    monkeypatch.setattr(probe.vq, "prefill", capture)
    with torch.inference_mode():
        seg = probe.collect(model, torch.randint(0, 64, (n,), generator=gen).tolist(), selector, deployed)
    assert not selector.seen
    scaled, stream = [], {}
    quantize = comp._quantize

    def quant(x, body):
        scaled.append(x.clone())
        return quantize(x, body)

    def encode(sym, grp, ngroups):
        stream.update(sym=sym, grp=grp)
        return {}

    monkeypatch.setattr(comp, "_quantize", quant)
    monkeypatch.setattr(v10.tcoder, "encode", encode)
    obj = comp.compress(kv, None, {})
    mask = v10.unpack_mask(obj["mask"], lcount * heads, n - v10.SINK).reshape(lcount, heads, -1)
    counts = torch.zeros(50, 256, dtype=torch.int64)
    kept = matched = 0
    for l, layer in enumerate(seg.layers):
        for j, step in enumerate(probe.STEPS):
            blocks = []
            for h, row in enumerate(layer):
                assert torch.equal(row.pos, mask[l, h].nonzero().flatten() + v10.SINK)
                grid = probe.Grid(row.y[j], row.pos, n, var[l, j, h], j, step)
                blocks.append(grid.y / grid.width)
                counts[j * 25:(j + 1) * 25] += grid.counts(grid.q)
                if j == 0:
                    kept += len(row.pos)
                    if l:
                        matched += int((mask[l - 1, h] & mask[l, h]).sum())
            torch.testing.assert_close(torch.cat(blocks), scaled[l * 2 + j], atol=0, rtol=0)
    sym = stream["sym"].int()
    idx = stream["grp"].long() * 256 + torch.where(sym.abs() <= 127, sym + 127, 255)
    assert torch.equal(counts.flatten(), idx.bincount(minlength=50 * 256))
    stats = probe.geometry(seg)
    assert stats["with_previous_layer"] == matched
    assert stats["share_all"] == matched / kept
    assert sum(stats["gap_counts"].values()) == kept - lcount * heads
    assert 0 < matched < stats["eligible"]
    weights, sizes = probe.fit([seg])
    score = probe.measure(seg, var, weights)
    for j, kind in enumerate("KV"):
        assert sum(g["symbols"] for g in score["methods"]["baseline"][kind]["groups"]) == counts[j*25:(j+1)*25].sum()
        assert sizes["earlier_heads"][j] == 2 * d * d * lcount


def test_decision_weights_order_and_mse():
    def metrics(kbits, vbits, mse=1):
        return {kind: dict(bits=b, scalars=100, mse=mse) for kind, b in zip("KV", (kbits, vbits))}

    methods = {"baseline": metrics(80, 20), "cross_kind/native": metrics(72, 12),
               "ar/integer": metrics(78, 18), "ar/native": metrics(70, 18, 1.01)}
    sizes = {"cross_kind": [probe.CAP - 2, 8], "ar": [2, 2]}
    result = probe.summarize([dict(methods=methods)], sizes)
    pairs = {(p["K"], p["V"]): p for p in result["candidates"]}
    assert ("cross_kind/native", "cross_kind/native") not in pairs
    assert ("ar/native", "cross_kind/native") not in pairs
    assert not pairs["baseline", "cross_kind/native"]["qualifies"]
    assert not pairs["cross_kind/native", "ar/integer"]["qualifies"]
    assert not pairs["ar/native", "baseline"]["matched_mse"]
    winner = result["qualifying_pair"]
    assert (winner["K"], winner["V"]) == ("ar/integer", "cross_kind/native")
    assert winner["saving"] == .10


def test_spatial_predictors_read_reconstructed_matching_slots(monkeypatch):
    monkeypatch.setattr(probe.v10, "TAIL", 2)
    n = 16
    pos = [[4, 7, 14, 15], [6, 7, 14, 15], [4, 6, 14, 15]]
    gen = torch.Generator().manual_seed(132)
    layers, weights = [], {}
    for l in range(3):
        layer = []
        for h in range(3):
            layer.append(probe.Head(torch.tensor(pos[(h + l) % 3]), torch.randn(2, 4, 1, generator=gen)))
            for j in (0, 1):
                for arm in probe.ARMS:
                    rows = h if arm == "earlier_heads" else 1
                    weights[l, h, j, arm] = torch.full((rows, 1), .625).half()
                weights[l, h, j, "ar"] = torch.tensor([.625]).half()
        layers.append(layer)
    seg = probe.Segment(n, layers)
    scored = probe.measure(seg, torch.ones(3, 2, 3, 1), weights)
    for arm in ("previous_layer", "earlier_heads"):
        for j, kind in enumerate("KV"):
            history, errors = {}, []
            for l, layer in enumerate(layers):
                for h, head in enumerate(layer):
                    sources = [(l - 1, h)] if arm == "previous_layer" else [(l, k) for k in range(h)]
                    for t, y in zip(head.pos.tolist(), head.y[j, :, 0].tolist()):
                        p = .625 * sum(history.get((a, b, t), 0.) for a, b in sources)
                        width = probe.STEPS[j] / (2 if t >= n - 2 else 1)
                        decoded = p + round((y - p) / width) * width
                        history[l, h, t] = decoded
                        errors.append((decoded - y)**2)
            assert scored["methods"][f"{arm}/native"][kind]["mse"] == pytest.approx(np.mean(errors), abs=1e-7)
    result = probe.results([scored, scored], {a: [0, 0] for a in probe.ARMS})
    assert result["open_variance_ratio"] == scored["open_variance_ratio"]
    assert result["selection"]["with_previous_layer"] == 2 * scored["selection"]["with_previous_layer"]
    for kinds in result["methods"].values():
        for metrics in kinds.values():
            bits = sum(g["entropy_bits"] + 16 * g["escapes"] for g in metrics["groups"])
            assert metrics["bits"] == pytest.approx(bits)
