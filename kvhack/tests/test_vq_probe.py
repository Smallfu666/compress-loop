"""CPU checks for the c20 measurement, including v10 and a small real Qwen prefill."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import vq_probe as probe


@pytest.mark.parametrize("steps,tail", [((1., 1.), 0), ((1.6, 1.5), 5)])
def test_transform_and_uniform_stream_match_compress(tmp_path, monkeypatch, steps, tail):
    v10 = probe.v10
    gen = torch.Generator().manual_seed(8)
    h, n, d = 2, 31, 8
    basis = torch.linalg.qr(torch.randn(1, 2, h, d, d, generator=gen))[0]
    var = torch.logspace(-3, 1, d).repeat(1, 2, h, 1)
    klt = tmp_path / "klt.pt"
    torch.save({"head_all": (basis.half(), var)}, klt)
    q, scale = probe.quantise(basis.half())
    packed = tmp_path / "assets.pt"
    torch.save(dict(q=q, scale=scale, var=var, unit="head", w=torch.zeros(1, h, 4), b=torch.zeros(1, h)), packed)
    for name, value in dict(ASSETS=str(packed), KEEP="1", STEP_K=str(steps[0]), STEP_V=str(steps[1]), TAILSTEP="0.5",
                            TIERS="", RND="0.5", SHRINK="0", ROWNORM="0", NORM_K="0", NORM_V="0",
                            DUMP="", LOG="").items():
        monkeypatch.setenv("KVH_" + name, value)
    monkeypatch.setattr(v10, "TAIL", tail)
    comp = v10.KVCompressor(None, None)
    transform_basis, _ = probe.basis_from_store(klt, "cpu")
    pair = tuple(torch.randn(1, h, n, d, generator=gen).bfloat16() for _ in "KV")
    comp.seen[0] = torch.ones(h, n)
    scaled, stream = [], {}
    original = comp._quantize

    def capture(x, body):
        scaled.append(x.clone())
        return original(x, body)

    def encode(sym, grp, ngroups):
        stream.update(sym=sym.long(), grp=grp.long())
        return {}

    monkeypatch.setattr(comp, "_quantize", capture)
    monkeypatch.setattr(v10.tcoder, "encode", encode)
    obj = comp.compress([pair], None, {})
    for j, step in enumerate(comp.step):
        y, mu, s = probe.transform(pair[j], transform_basis[0, j], j, v10.rope_cos_sin(n, d, "cpu"))
        widths = torch.full((n - v10.SINK, 1), step)
        if tail:
            widths[-tail:] /= 2
        torch.testing.assert_close(y / widths, scaled[j].reshape_as(y), atol=0, rtol=0)
        assert torch.equal(mu, obj["mu"][0, j]) and torch.equal(s, obj["s"][0, j])
        _, counts = probe.uniform(y, var[0, j], step, j, v10.TAIL)
        use = stream["grp"] // 25 == j
        idx = (stream["grp"][use] % 25) * 256 + stream["sym"][use] + 127
        assert torch.equal(counts.flatten(), idx.bincount(minlength=25 * 256))


def test_gaussian_one_bit_lloyd_and_entropy():
    gen = torch.Generator().manual_seed(20)
    x = torch.randn(1, 12000, 1, generator=gen)
    held = torch.randn(1, 16000, 1, generator=gen)
    c = probe.kmeans(x, 2, 12)
    ids = probe.nearest(held, c)
    expected = math.sqrt(2 / math.pi)
    torch.testing.assert_close(c.flatten(), torch.tensor([-expected, expected]), rtol=0, atol=0.035)
    mse = (held - probe.lookup(c, ids)).square().mean().item()
    assert mse == pytest.approx(1 - 2 / math.pi, abs=0.014)
    assert float(probe.index_bits(ids, 2, 2)) / ids.numel() == pytest.approx(1, abs=0.002)
    counts = torch.tensor([[2, 1, 1], [0, 0, 9], [0, 0, 0]])
    assert probe.entropy_bits(counts).tolist() == [6.0, 0.0, 0.0]


def test_vector_centroids_and_residual_stage():
    # Two independent books, with additional within-cluster variation along the second axis.
    x = torch.tensor([[-6., -1.], [6., 1.], [-6., 1.], [6., -1.]]).repeat(20, 1)
    train = torch.stack((x, x + 20))
    test = train.flip(1)
    c = probe.kmeans(train, 2, 4)
    torch.testing.assert_close(c[0], torch.tensor([[-6., 0.], [6., 0.]]))
    torch.testing.assert_close(c[1], c[0] + 20)
    decoded, bits, size = probe.fit_codes(train, test, 2, True, 4, 2)
    assert torch.equal(decoded, test)
    assert bits.tolist() == [2 * test.shape[1]] * 2
    assert size == 2 * 2 * (2 + 2)


def test_measure_on_tiny_qwen(monkeypatch):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformers.models.qwen3 import modeling_qwen3

    cfg = Qwen3Config(vocab_size=64, hidden_size=32, head_dim=8, intermediate_size=48,
                      num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                      rope_parameters={"rope_type": "default", "rope_theta": 1e6})
    gen = torch.Generator().manual_seed(5)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8)
        model = Qwen3ForCausalLM(cfg).eval().bfloat16()
    original = modeling_qwen3.apply_rotary_pos_emb
    actual = []

    def capture(*args, **kwargs):
        q, k = original(*args, **kwargs)
        actual.append(q)
        return q, k

    monkeypatch.setattr(modeling_qwen3, "apply_rotary_pos_emb", capture)
    monkeypatch.setattr(probe.v10, "TAIL", 3)
    basis = torch.eye(8).expand(1, 2, 2, 8, 8)
    var = torch.linspace(0.05, 2.0, 8).expand_as(basis[..., 0])
    args = SimpleNamespace(cal_segments=2, queries=4, fit_per_segment=16)
    segments = torch.randint(0, 64, (4, 32), generator=gen).tolist()
    with torch.inference_mode():
        blocks = probe.collect(model, segments, basis, args, gen)
        fit, held, tests = blocks[0][0]
        assert len(fit) == len(held) == len(tests) == 2
        pos = torch.linspace(4, 31, 4).round().long()
        for i, log in enumerate(tests):
            torch.testing.assert_close(log.query, actual[2 + i][0, :, pos].reshape_as(log.query).float())
            assert float(log.reference.masked_select(~log.visible).abs().sum()) == 0
            assert log.squared_error(held[i]) < log.reference.square().sum() * 1e-4
        curves, groups, count = probe.measure(blocks, var, 2, gen, noise=(0.8, 0.4, 0.2))
    assert count == 2 * 2 * 28 * 8
    assert len(curves) == 10 and len(groups) == 4
    for arm, kinds in curves.items():
        for kind, points in kinds.items():
            for p in points:
                assert p["mse"] == pytest.approx(sum(p["mse_by_coefficient"]) / 8)
                assert p["bits"] >= 0 and (p["logit"] is None) == (kind == "V")
                assert (p["asset_bytes"] == 0) == (arm == "uniform")
    assert len(probe.comparisons(curves)) == 20


def test_gate_needs_one_feasible_pair_and_strict_combined_cap():
    def point(setting, rate, mse, logit, mib=0):
        return dict(setting=setting, bits=rate, mse=mse, logit=logit, asset_bytes=mib * probe.MIB)

    curves = {"uniform": {k: [point(step[j], 1, 1, None if j else 1) for step in probe.STEPS]
                          for j, k in enumerate("KV")}}
    curves["PQ8-adjacent"] = dict(K=[point(1, .6, .8, 1.1), point(2, .65, 1.1, .9), point(3, .8, 1, 1, 42)],
                                  V=[point(3, .75, .9, None, 38)])
    row = probe.comparisons(curves)[1]
    assert row["qualifying_pair"] is None
    assert row["kinds"]["K"]["measured"]["setting"] == 3
    curves["PQ8-adjacent"]["K"].append(point(4, .85, 1, 1, 41))
    assert probe.comparisons(curves)[1]["qualifying_pair"]["k_setting"] == 4
    assert probe.matched_rate([point(1, .4, 2, None), point(2, .8, 1, None)], "mse", 1.5) == pytest.approx(.6)
    assert probe.matched_rate([point(1, .4, 2, None)], "mse", 1) is None
