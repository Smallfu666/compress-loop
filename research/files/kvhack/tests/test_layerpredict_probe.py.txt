"""CPU contract for solutions/layerpredict_probe.py: python -m pytest tests/test_layerpredict_probe.py -q

Synthetic tensors only: the probe must use the quantized X, keep the fit and held-out splits apart, align
K/V and layer/head indices, compute both R^2 references and fail closed on a bad shape or a non-finite value.
"""
import ast
import copy
import inspect
import io
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "solutions"))

import layerpredict_probe as lp  # noqa: E402

D, H = 6, 2
ROWS = [torch.tensor([0, 2, 4, 6, 8, 10, 12, 14]), torch.tensor([1, 3, 5, 7, 9, 11, 13, 15])]
# One fixed map for every segment: the probe fits one W per transition, so the segments must share it.
P = torch.eye(D) + 0.15 * torch.randn(D, D, generator=torch.Generator().manual_seed(0))


def _pairs(seed, quant=0.25, rows=ROWS, d=D, heads=H, scale=1.0):
    """One transition: Y = X @ P with P a known projection, decoded X = round(X / quant) * quant."""
    g = torch.Generator().manual_seed(seed)
    n = rows[0].numel()
    x = scale * torch.randn(n, heads, d, generator=g)
    y = x @ P[:d, :d]
    dec = torch.round(x / quant) * quant
    clean = [[x[:, h] for h in range(heads)] for _ in range(2)]
    decoded = [[dec[:, h] for h in range(heads)] for _ in range(2)]
    target = [[y[:, h] for h in range(heads)] for _ in range(2)]
    return lp.align_transition(clean, decoded, target, rows, rows)


def _fit(*pair_sets, variants=("clean", "decoded"), d=D):
    stats, cov = {}, {}
    for pairs in pair_sets:
        lp.accumulate(stats, cov, 0, pairs, variants)
    return stats, cov


def _run(quant=0.25, fit_seeds=(1, 2), hold_seeds=(3, 4), **kw):
    fit_a, cov_a = _fit(_pairs(fit_seeds[0], quant), **kw)
    fit_b, cov_b = _fit(_pairs(fit_seeds[1], quant), **kw)
    hold, cov_h = _fit(*(_pairs(s, quant) for s in hold_seeds), **kw)
    report = lp.run_probe(fit_a, fit_b, hold, dim=D, layers=2, heads=H, coverage=cov_h, **kw)
    return report, (fit_a, fit_b, hold)


def test_clean_and_decoded_modes_fit_different_tables():
    report, (fit_a, fit_b, _hold) = _run(quant=0.5)
    clean = report["variants"]["clean"]["summary"]["overall"]["r2"]
    decoded = report["variants"]["decoded"]["summary"]["overall"]["r2"]
    assert clean > 0.999
    assert 0.5 < decoded < clean  # the quantization noise is what the decoded mode has to live with
    # the stored matrices differ: the predictor is not silently fitted on clean X in both modes
    table_clean = lp.fit_table(lp.merge_stats(lp.variant_stats(fit_a, "clean"), lp.variant_stats(fit_b, "clean")),
                               {k: report["lambda"]["clean"][k]["rho"] for k in lp.KINDS}, "float16")
    table_dec = lp.fit_table(lp.merge_stats(lp.variant_stats(fit_a, "decoded"),
                                            lp.variant_stats(fit_b, "decoded")),
                             {k: report["lambda"]["decoded"][k]["rho"] for k in lp.KINDS}, "float16")
    assert not torch.allclose(table_clean["w"], table_dec["w"])


def test_predictor_scores_the_quantized_x_not_the_clean_one():
    # decoded X is zero, so a decoded-mode fit can only predict zero and its held-out R^2 must be 0.
    g = torch.Generator().manual_seed(7)
    x = torch.randn(ROWS[0].numel(), H, D, generator=g)
    y = x @ (torch.eye(D) + 0.15 * torch.randn(D, D, generator=g))
    clean = [[x[:, h] for h in range(H)] for _ in range(2)]
    zero = [[torch.zeros_like(x[:, h]) for h in range(H)] for _ in range(2)]
    target = [[y[:, h] for h in range(H)] for _ in range(2)]
    pairs = lp.align_transition(clean, zero, target, ROWS, ROWS)
    fit_a, cov = _fit(pairs)
    report = lp.run_probe(fit_a, copy.deepcopy(fit_a), copy.deepcopy(fit_a), dim=D, layers=2, heads=H,
                          coverage=cov)
    assert report["variants"]["clean"]["summary"]["overall"]["r2"] > 0.999
    assert abs(report["variants"]["decoded"]["summary"]["overall"]["r2"]) < 1e-6
    assert abs(report["cross_variant"]["fit_clean_eval_decoded"]["overall"]["r2"]) < 1e-6


def test_shared_rows_and_head_indices_are_not_misaligned():
    prev_rows = torch.tensor([0, 2, 4, 6])
    next_rows = torch.tensor([1, 2, 4, 7])
    # every entry encodes (kind, head, position), so a wrong index is visible in the value itself
    def rows_of(kind, head):
        return torch.tensor([[100 * kind + 10 * head + pos] + [0.0] * (D - 1) for pos in prev_rows.tolist()])

    def target_of(kind, head):
        return torch.tensor([[100 * kind + 10 * head + 50 + pos] + [0.0] * (D - 1) for pos in next_rows.tolist()])

    clean = [[rows_of(j, h) for h in range(2)] for j in range(2)]
    target = [[target_of(j, h) for h in range(2)] for j in range(2)]
    pairs = lp.align_transition(clean, clean, target, [prev_rows] * 2, [next_rows] * 2)
    for (j, h), p in pairs.items():
        assert p["n_common"] == 2 and p["n_target"] == 4
        for variant in ("clean", "decoded"):
            x, y = p[variant]
            assert x[:, 0].tolist() == [100 * j + 10 * h + 2, 100 * j + 10 * h + 4]
            assert y[:, 0].tolist() == [100 * j + 10 * h + 52, 100 * j + 10 * h + 54]
    assert lp.coverage_summary({(0, 0): [2, 4]})["overall"]["fraction"] == 0.5
    with pytest.raises(ValueError):
        lp.align_transition(clean, clean, target, [prev_rows], [next_rows] * 2)
    with pytest.raises(ValueError):
        lp.align_transition(clean, clean, target, [prev_rows] * 2, [next_rows[:3]] * 2)


def test_r2_references_are_zero_prediction_and_centered():
    y = torch.tensor([[2.0, 0.0], [4.0, 0.0]])
    st = lp.Stats(2).add(y, y)
    zero = lp.r2_stats(st, torch.zeros(2, 2))
    assert zero["denom"] == 20.0 and zero["e"] == 20.0 and zero["r2"] == 0.0
    assert zero["denom_centered"] == 2.0 and zero["r2_centered"] == -9.0  # predicting the mean is not the reference
    exact = lp.r2_stats(st, torch.eye(2))
    assert exact["r2"] == 1.0 and exact["r2_centered"] == 1.0
    direct = lp.r2_direct(y, y @ torch.eye(2))
    assert direct["e"] == exact["e"] and direct["denom"] == exact["denom"] and direct["r2"] == exact["r2"]


def test_held_out_rows_cannot_change_w_or_lambda():
    report, (fit_a, fit_b, hold) = _run()
    clean_w = lp.table_weights(lp.fit_table(
        lp.merge_stats(lp.variant_stats(fit_a, "clean"), lp.variant_stats(fit_b, "clean")),
        {k: report["lambda"]["clean"][k]["rho"] for k in lp.KINDS}))
    poisoned = copy.deepcopy(hold)
    for variants in poisoned.values():
        for st in variants.values():
            st.g_xx.mul_(1e6)
            st.g_xy.mul_(-1e3)
            st.g_yy.mul_(1e6)
            st.sum_y.mul_(-1e3)
    bad = lp.run_probe(fit_a, fit_b, poisoned, dim=D, layers=2, heads=H, coverage={})
    assert bad["lambda"]["clean"] == report["lambda"]["clean"]
    clean_w2 = lp.table_weights(lp.fit_table(
        lp.merge_stats(lp.variant_stats(fit_a, "clean"), lp.variant_stats(fit_b, "clean")),
        {k: bad["lambda"]["clean"][k]["rho"] for k in lp.KINDS}))
    assert torch.equal(clean_w, clean_w2)
    assert bad["variants"]["clean"]["summary"]["overall"]["r2"] != report["variants"]["clean"]["summary"]["overall"]["r2"]


def test_a_variant_mismatch_is_reported_separately():
    g = torch.Generator().manual_seed(11)
    x = torch.randn(ROWS[0].numel(), H, D, generator=g)
    y = x @ (torch.eye(D) + 0.15 * torch.randn(D, D, generator=g))
    clean = [[x[:, h] for h in range(H)] for _ in range(2)]
    half = [[0.5 * x[:, h] for h in range(H)] for _ in range(2)]  # a decoded variant with a different scale
    target = [[y[:, h] for h in range(H)] for _ in range(2)]
    fit_a, cov = _fit(lp.align_transition(clean, half, target, ROWS, ROWS))
    report = lp.run_probe(fit_a, copy.deepcopy(fit_a), copy.deepcopy(fit_a), dim=D, layers=2, heads=H,
                          coverage=cov)
    matched = report["variants"]["clean"]["summary"]["overall"]["r2"]
    cross = report["cross_variant"]["fit_clean_eval_decoded"]["overall"]["r2"]
    assert matched > 0.999 and cross < matched - 0.1


def test_energy_weighting_is_pooled_not_a_pair_mean():
    g = torch.Generator().manual_seed(5)
    big = 10 * torch.randn(8, 4, generator=g)
    small = 0.1 * torch.randn(8, 4, generator=g)
    a = lp.Stats(4).add(big, big)  # r2 = 1, large energy
    b = lp.Stats(4).add(torch.zeros_like(small), small)  # r2 = 0, small energy
    rows = [{"kind": "K", "transition": 0, "head": 0, "n": a.n, **lp.r2_stats(a, torch.eye(4))},
            {"kind": "K", "transition": 0, "head": 0, "n": b.n, **lp.r2_stats(b, torch.zeros(4, 4))}]
    summary = lp.summarise(rows)
    assert summary["overall"]["r2"] > 0.999
    assert summary["quantiles"]["K"]["mean"] == 0.5


def test_bad_shapes_and_nonfinite_values_fail_closed():
    st = lp.Stats(D)
    x, y = torch.randn(4, D), torch.randn(4, D)
    for bad_x, bad_y in ((x[:, :D - 1], y), (x, y[:3]), (torch.full_like(x, float("nan")), y), (x, torch.full_like(y, float("inf")))):
        with pytest.raises(ValueError):
            lp.Stats(D).add(bad_x, bad_y)
    for lam in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            lp.ridge_solve(st.g_xx + torch.eye(D), st.g_xy, lam)
    with pytest.raises(ValueError):
        lp.kl_coeffs(x, torch.zeros(D), torch.zeros(D), torch.eye(D))  # zero scale
    with pytest.raises(ValueError):
        lp.kl_coeffs(x, torch.zeros(D), torch.ones(D), torch.eye(D)[: D - 1])
    with pytest.raises(ValueError):
        lp.predict_coeffs(x, torch.eye(D)[: D - 1])
    with pytest.raises(ValueError):
        lp.asset_bytes("int4")
    table = lp.fit_table({(0, 0, 0): lp.Stats(D).add(x, y)}, {"K": 1e-3, "V": 1e-3}, "float16")
    for broken in (
        dict(table, w=table["w"][:, :D - 1]),
        dict(table, keys=[[0, 0, 0], [0, 0, 0]]),
        dict(table, dtype="int8"),
        dict(table, w=table["w"].clone().fill_(float("nan"))),
        dict(table, format=2),
    ):
        with pytest.raises(ValueError):
            lp.check_table(broken)


def test_table_roundtrip_and_asset_bytes_arithmetic():
    st = {(0, 0, 0): lp.Stats(D).add(torch.randn(16, D), torch.randn(16, D)),
          (0, 1, 1): lp.Stats(D).add(torch.randn(16, D), torch.randn(16, D))}
    table = lp.fit_table(st, {"K": 1e-3, "V": 1e-3}, "int8")
    buf = io.BytesIO()
    torch.save(table, buf)
    loaded = torch.load(io.BytesIO(buf.getvalue()), weights_only=False)
    assert lp.table_index(loaded) == {(0, 0, 0): 0, (0, 1, 1): 1}
    assert loaded["dtype"] == "int8" and loaded["w"].dtype == torch.int8
    assert loaded["bytes"]["per_matrix"] == D * D + D * 2
    assert lp.table_weights(loaded).shape == (2, D, D)
    fp16, int8 = lp.asset_bytes("float16"), lp.asset_bytes("int8")
    matrices = (36 - 1) * 2 * 8
    assert matrices == 560 and fp16["total_bytes"] == 560 * 128 * 128 * 2 == 18_350_080
    assert int8["total_bytes"] == 560 * (128 * 128 + 128 * 2) == 9_318_400
    assert fp16["total_mib"] == pytest.approx(17.5, abs=0.01)
    assert fp16["per_item_bytes"] == 0 and fp16["headroom_bytes"] > 0 and int8["headroom_bytes"] > 0
    assert fp16["headroom_bytes"] == lp.BUDGET_BYTES - fp16["existing_bytes"] - fp16["total_bytes"]


def test_predictor_helper_is_pure_and_takes_only_two_tensors():
    tree = ast.parse((ROOT / "solutions" / "layerpredict_probe.py").read_text())
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            top.add((node.module or "").split(".")[0])
    assert "torch" in top
    assert not top & {"transformers", "huggingface_hub", "requests", "socket", "urllib", "pyarrow"}
    assert list(inspect.signature(lp.predict_coeffs).parameters) == ["prev_coeff", "w"]
    x, w = torch.randn(5, D), torch.randn(D, D)
    assert torch.equal(lp.predict_coeffs(x, w), x @ w)


def test_report_names_the_probe_and_its_unmeasured_parts():
    report, _ = _run()
    assert report["criteria"] == "CPU only; no GPU preregistered"
    assert report["r2_measured"] is False and report["unmeasured"]
    assert "conditional" in report["claim"] and "whole-codec saving" in report["claim"]
    assert report["conditional"] is True and "shared selected positions" in report["r2_scope"]
    assert report["unscored"]["y_energy"] is None
    for variant in ("clean", "decoded"):
        pair = report["variants"][variant]["pairs"][0]
        assert {"n", "e", "denom", "r2", "lambda"} <= set(pair)
        assert report["variants"][variant]["summary"]["by_kind"]["K"]["r2"] is not None
    assert report["coverage"]["overall"]["fraction"] == 1.0
    assert set(report["assets"]) == {"float16", "int8"}


def test_decoded_cache_path_uses_the_packed_tensor_and_real_rope():
    """The non-synthetic coefficient path: v10's de-rotated K/V, packed decoded rows, real rope helpers."""
    import solutions.v10 as v10

    n, heads, d, nsink = 12, 2, 4, 2
    rows = [torch.tensor([0, 3, 5]), torch.tensor([1, 2, 7])]
    mu = torch.zeros(2, heads, d)
    scale = torch.ones(2, heads)
    basis = torch.eye(d).expand(2, heads, d, d).contiguous()
    g = torch.Generator().manual_seed(3)
    raw = (torch.randn(n, heads, d, generator=g), torch.randn(n, heads, d, generator=g))
    # a decoded cache whose kept rows carry a known offset, packed after the sinks as v10.decompress does
    cos, sin = v10.rope_cos_sin(n, d, "cpu")
    dec = []
    for kind in (0, 1):
        t = torch.zeros(heads, n, d)
        for h, r in enumerate(rows):
            pos = nsink + r
            kept = raw[kind][pos, h]
            if kind == 0:  # add the offset before RoPE, then rotate: the inverse leaves exactly +1
                kept = v10.rope(kept, cos[pos, 0], sin[pos, 0], inverse=True) + 1.0
                kept = v10.rope(kept, cos[pos, 0], sin[pos, 0])
            else:
                kept = kept - 1.0
            t[h, nsink:nsink + r.numel()] = kept
        dec.append(t)
    picks = [torch.arange(r.numel()) for r in rows]  # the packed block holds kept rows in order
    out = lp._layer_coeffs(v10, raw, tuple(dec), mu, scale, basis, rows, picks, nsink, cos, sin)
    for kind in (0, 1):
        for h, r in enumerate(rows):
            clean = raw[kind][nsink + r, h]
            if kind == 0:
                clean = v10.rope(clean, cos[nsink + r, 0], sin[nsink + r, 0], inverse=True)
            assert torch.allclose(out["clean"][kind][h], clean, atol=1e-6)
            got = out["decoded"][kind][h]
            assert not torch.allclose(got, out["clean"][kind][h])
            delta = got - out["clean"][kind][h]
            assert torch.allclose(delta, torch.full_like(delta, 1.0 if kind == 0 else -1.0), atol=1e-5)


def test_stats_detach_to_cpu_float64():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(D, 6, generator=g).t()  # [6, D], non-contiguous
    x.requires_grad_(True)
    y = torch.randn(6, D, generator=g)
    st = lp.Stats(D).add(x, y)
    assert st.g_xx.device.type == "cpu" and st.g_xx.dtype == torch.float64
    assert st.g_xy.device.type == "cpu" and st.sum_y.dtype == torch.float64
    xd = x.detach().double()
    assert torch.allclose(st.g_xx, xd.T @ xd) and torch.allclose(st.g_xy, xd.T @ y.double())
    assert st.n == 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA; the CPU suite does not prove the GPU path")
def test_stats_accepts_cuda_and_keeps_cpu_accumulators():
    x = torch.randn(6, D, device="cuda")
    y = torch.randn(6, D, device="cuda")
    st = lp.Stats(D).add(x, y)
    assert st.g_xx.device.type == "cpu" and st.g_xx.dtype == torch.float64
    xd = x.detach().double().cpu()
    assert torch.allclose(st.g_xx, xd.T @ xd)
    assert torch.allclose(st.g_xy, xd.T @ y.detach().double().cpu())


def test_sample_rows_applies_the_head_offset_and_returns_packed_picks():
    kept = torch.tensor([0, 2, 4, 6])
    sampled = torch.tensor([10, 4, 14, 6])  # absolute positions, unsorted as plan returns them
    rows, picks = lp.sample_rows(kept, sampled, nsink=4)
    assert rows.tolist() == [0, 2, 6]  # absolute 4, 6, 10
    assert picks.tolist() == [0, 1, 3]  # indices into kept, for the packed decoded block
    rows2, picks2 = lp.sample_rows(kept, torch.tensor([4, 8]), nsink=4)
    assert rows2.tolist() == [0, 4] and picks2.tolist() == [0, 2]  # absolute 4 and 8
    assert lp.sample_rows(kept, [], nsink=4)[0].numel() == 0
    with pytest.raises(ValueError):
        lp.sample_rows(kept, sampled, nsink=-1)


def test_per_kind_and_transition_expose_n_and_coverage():
    pairs = _pairs(5)
    stats = {}
    for (j, h), p in pairs.items():
        for variant in ("clean", "decoded"):
            x, y = p[variant]
            stats.setdefault((0, j, h), {}).setdefault(variant, lp.Stats(D)).add(x[:3], y[:3])
    cov = {(0, h): [3, 8] for h in range(H)}
    report = lp.run_probe(stats, copy.deepcopy(stats), copy.deepcopy(stats), dim=D, layers=2, heads=H,
                          coverage=cov)
    summary = report["variants"]["clean"]["summary"]
    assert summary["overall"]["n"] == 3 * 2 * H
    for kind in lp.KINDS:
        assert summary["by_kind"][kind]["n"] == 3 * H
        assert summary["by_kind"][kind]["coverage"] == pytest.approx(3 / 8)
        assert summary["by_kind"][kind]["unscored_rows"] == 5 * H
        assert summary["by_transition"]["0"][kind]["n"] == 3 * H
    assert summary["by_transition"]["0"]["coverage"]["n_target"] == 8 * H
    pair = summary["pairs"][0] if "pairs" in summary else report["variants"]["clean"]["pairs"][0]
    assert pair["n_target"] == 8 and pair["coverage"] == pytest.approx(3 / 8)
    assert report["coverage"]["overall"]["unscored_rows"] == 5 * H
    assert report["unscored"] == {"rows": 5 * H, "fraction": pytest.approx(5 / 8), "y_energy": None,
                                  "note": report["unscored"]["note"]}


def test_a_held_out_pair_without_a_matrix_fails_loudly():
    fit_a, _ = _fit(_pairs(1))
    fit_a = {k: v for k, v in fit_a.items() if k[2] == 0}  # head 1 never entered the fit
    hold, cov = _fit(_pairs(2))
    with pytest.raises(ValueError, match="no fitted matrix"):
        lp.run_probe(fit_a, copy.deepcopy(fit_a), hold, dim=D, layers=2, heads=H, coverage=cov)


def test_tiny_cpu_collect_smoke(monkeypatch, tmp_path):
    """A real collect on a tiny Qwen3 on CPU. It proves the CPU plumbing, not the GPU path or a Qwen3-8B R2."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    import solutions.v10 as v10

    layers, heads, d, hidden = 2, 2, 4, 8
    cfg = Qwen3Config(vocab_size=32, hidden_size=hidden, intermediate_size=16, num_hidden_layers=layers,
                      num_attention_heads=2, num_key_value_heads=heads, head_dim=d,
                      max_position_embeddings=64, rope_theta=1e6, tie_word_embeddings=True)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).eval()
    assets = dict(w=torch.randn(layers, heads, hidden), b=torch.zeros(layers, heads),
                  q=torch.randint(-3, 4, (layers, 2, heads, d, d), dtype=torch.int8),
                  scale=torch.ones(layers, 2, heads, d), var=torch.ones(layers, 2, heads, d), unit="head")
    path = tmp_path / "assets.pt"
    torch.save(assets, path)
    for key, value in dict(KVH_ASSETS=str(path), KVH_KEEP="0.5", KVH_STEP_K="1.0", KVH_STEP_V="1.5",
                           KVH_TAILSTEP="0.5").items():
        monkeypatch.setenv(key, value)
    for key in ("KVH_SHRINK", "KVH_ROWNORM", "KVH_RND", "KVH_LOG"):
        monkeypatch.delenv(key, raising=False)
    comp = v10.KVCompressor(model, None)
    n, sampled = 32, torch.tensor([4, 6, 8, 10, 12, 14, 16, 18])
    g = torch.Generator().manual_seed(1)
    segs = [(torch.randint(0, cfg.vocab_size, (n,), generator=g).tolist(), sampled) for _ in range(4)]
    fit_a, fit_b, hold, cov_a, cov_b, cov_h, meta = lp.collect(
        model, comp, segs, str(path), layer_step=1, hold_every=4, head=4)
    assert meta["layers"] == layers and meta["sampled_per_segment"] == 8
    assert fit_a and fit_b and hold
    # the 8 sampled positions, not the full 28-token body, decide the scored rows
    assert cov_h[(0, 0)] == [8, 8]
    assert all(st["decoded"].n == 8 for st in hold.values())
    assert any(not torch.equal(st["clean"].g_xx, st["decoded"].g_xx) for st in hold.values())
    report = lp.run_probe(fit_a, fit_b, hold, dim=meta["dim"], layers=meta["layers"], heads=meta["heads"],
                          coverage=cov_h)
    assert report["conditional"] is True and report["pairs_without_matrix"] == {"clean": 0, "decoded": 0}
    assert report["coverage"]["overall"]["n_target"] == 8 * heads
    assert report["variants"]["clean"]["summary"]["overall"]["n"] == 8 * heads * 2
    # a plan that samples from a different offset than the codec's sinks must not be silently accepted
    with pytest.raises(ValueError, match="sinks"):
        lp.collect(model, comp, segs[:1], str(path), head=3)


def test_nsink_offset_clean_and_decoded_use_absolute_positions():
    """nsink=4, selected body rows 0/4/7 (absolute 4/8/11): token 0 must not stand in for token 4."""
    import solutions.v10 as v10

    n, heads, d, nsink = 16, 1, 4, 4
    rows = [torch.tensor([0, 4, 7])]
    mu = torch.zeros(2, heads, d)
    scale = torch.ones(2, heads)
    basis = torch.eye(d).expand(2, heads, d, d).contiguous()
    cos, sin = v10.rope_cos_sin(n, d, "cpu")
    base = torch.arange(n, dtype=torch.float32)[:, None].repeat(1, d)  # de-rotated value = absolute position
    raw_k = v10.rope(base, cos[:, 0], sin[:, 0])  # [n, d] post-RoPE
    raw = (raw_k[:, None, :], base[:, None, :])
    picks = [torch.arange(rows[0].numel())]
    dec = []
    for src in (raw_k, base):
        t = torch.zeros(heads, n, d)
        t[0, nsink:nsink + rows[0].numel()] = src[nsink + rows[0]]  # decoded kept rows, packed after the sinks
        dec.append(t)
    out = lp._layer_coeffs(v10, raw, tuple(dec), mu, scale, basis, rows, picks, nsink, cos, sin)
    expected = base[nsink + rows[0]]  # 4, 8, 11
    for kind in (0, 1):
        assert torch.allclose(out["clean"][kind][0], expected, atol=1e-5)
        assert torch.allclose(out["decoded"][kind][0], expected, atol=1e-5)
    # the body-relative reads 0, 4, 7 are not what a correct absolute-position read returns
    assert not torch.allclose(out["clean"][0][0], base[rows[0]], atol=1e-5)


def test_zero_row_pairs_keep_their_target_rows_in_group_coverage():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(2, D, generator=g)
    st = lp.Stats(D).add(x, x @ P)
    fit = {(0, 0, 0): {"clean": copy.deepcopy(st), "decoded": copy.deepcopy(st)},
           (0, 1, 0): {"clean": copy.deepcopy(st), "decoded": copy.deepcopy(st)}}
    hold = {(0, 0, 0): {"clean": copy.deepcopy(st), "decoded": copy.deepcopy(st)},
            (0, 1, 0): {"clean": copy.deepcopy(st), "decoded": copy.deepcopy(st)},
            (0, 1, 1): {"clean": lp.Stats(D), "decoded": lp.Stats(D)}}  # no held-out common rows
    cov = {(0, 0): [2, 4], (0, 1): [0, 6]}
    report = lp.run_probe(fit, copy.deepcopy(fit), hold, dim=D, layers=2, heads=2, coverage=cov)
    assert report["coverage"]["overall"]["fraction"] == pytest.approx(0.2)
    assert report["coverage"]["overall"]["unscored_rows"] == 8
    summary = report["variants"]["clean"]["summary"]
    for kind in lp.KINDS:
        assert summary["by_kind"][kind]["coverage"] == pytest.approx(0.2)  # not the positive-numerator 0.5
        assert summary["by_kind"][kind]["unscored_rows"] == 8
        assert summary["by_kind"][kind]["n"] == 2
        assert summary["by_transition"]["0"][kind]["coverage"] == pytest.approx(0.2)
        assert summary["by_transition"]["0"][kind]["unscored_rows"] == 8
    assert summary["by_transition"]["0"]["coverage"]["n_target"] == 10
    assert report["variants"]["clean"]["pairs"][0]["coverage"] == pytest.approx(0.5)  # that pair's own coverage
    assert report["unscored"]["rows"] == 8 and report["unscored"]["fraction"] == pytest.approx(0.8)
