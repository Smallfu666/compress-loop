"""CPU contract for solutions/v14_patch.py: python -m pytest tests/test_v14_patch.py -q

The patch is a research prototype: these tests prove the storage format, the cap/median selection, the 4-bit
round trip and that KVH_PATCH_FRAC=0 is exactly v10. They say nothing about quality at 150x, and no GPU is used.
"""
import io
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "solutions"))  # where the codecs look for tcoder

import solutions.v10 as v10  # noqa: E402
import solutions.v14_patch as v14  # noqa: E402

L, H, D, N = 3, 2, 16, 302
SINK, TAIL = 2, 8
BASE = v14.PATCH_ROW_BASE


@pytest.fixture(autouse=True)
def small(monkeypatch):
    for m in (v10, v14):
        monkeypatch.setattr(m, "SINK", SINK)
        monkeypatch.setattr(m, "TAIL", TAIL)
    for k in ("KVH_KEEP", "KVH_STEP_K", "KVH_STEP_V", "KVH_TAILSTEP", "KVH_ROWNORM", "KVH_ASSETS",
              "KVH_LOG", "KVH_PATCH_FRAC", "KVH_PATCH_MEDIAN"):
        monkeypatch.delenv(k, raising=False)


def basis_store(seed=0, low_var=False):
    g = torch.Generator().manual_seed(seed)
    var = torch.linspace(3.0, 0.05, D)
    var = var / var.mean()
    if low_var:  # the last half of the columns sits far below the step, so v10 never codes them
        var[D // 2:] = 1e-12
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


def assets_dict(store, unit="head"):
    basis, var = store[f"{'head' if unit == 'head' else 'lay'}_all"]
    scale = basis.float().abs().amax(-2, keepdim=True).clamp_min(1e-30) / 127
    q = (basis.float() / scale).round().clamp(-127, 127).to(torch.int8)
    return dict(w=torch.zeros(L, H, 8), b=torch.zeros(L, H), q=q, scale=scale.squeeze(-2), var=var.float(),
                unit=unit)


def build(tmp_path, monkeypatch, frac=0.0, median=12.0, keep=1.0, step=(0.05, 0.05), tailstep=1.0,
          unit="head", store=None, tag="assets"):
    assets = tmp_path / f"{tag}.pt"
    torch.save(assets_dict(store or basis_store(), unit), assets)
    env = dict(KVH_ASSETS=str(assets), KVH_KEEP=str(keep), KVH_STEP_K=str(step[0]), KVH_STEP_V=str(step[1]),
               KVH_TAILSTEP=str(tailstep), KVH_ROWNORM="0", KVH_PATCH_FRAC=str(frac))
    if frac:
        env["KVH_PATCH_MEDIAN"] = str(median)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return v14.KVCompressor(None, None)


def scores_for(seed=0):
    return {l: torch.randn(H, N, generator=torch.Generator().manual_seed(seed + l)) for l in range(L)}


def compress(comp, kv, seed=0):
    comp.seen = scores_for(seed)
    return comp.compress(kv, None, {})


def saved(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def make_kv(n=N, seed=0):
    g = torch.Generator().manual_seed(seed)
    cos, sin = v10.rope_cos_sin(n, D, "cpu")
    kv = []
    for _ in range(L):
        out = []
        for _ in (0, 1):
            x = torch.randn(n, H, D, generator=g) + torch.randn(H, D, generator=g)[None]
            out.append(x)
        kv.append((v10.rope(out[0], cos, sin).transpose(0, 1)[None].bfloat16(),
                   out[1].transpose(0, 1)[None].bfloat16()))
    return kv


def make_spiked_kv(comp, spikes=(), seed=7):
    """KV built in the encoder's own basis coordinates; a spike is (layer, head, kind, token, coord, amplitude)."""
    g = torch.Generator().manual_seed(seed)
    cos, sin = v10.rope_cos_sin(N, D, "cpu")
    B, _ = comp._dev("cpu")
    kv = []
    for l in range(L):
        out = []
        for j in (0, 1):
            y = torch.randn(N, H, D, generator=g)
            for sl, sh, sj, tok, coord, amp in spikes:
                if (sl, sj) == (l, j):
                    y[tok, sh, coord] += amp
            x = torch.zeros(N, H, D)
            for h in range(H):
                x[:, h] = y[:, h] @ B[l, j, h].T
            out.append(x)
        kv.append((v10.rope(out[0], cos, sin).transpose(0, 1)[None].bfloat16(),
                   out[1].transpose(0, 1)[None].bfloat16()))
    return kv


def layout_of(comp, obj):
    steps, tstep = comp._read_steps(obj["steps"])
    nbody = obj["n"] - obj["nsink"]
    mask = v14.unpack_mask(obj["mask"], obj["layers"] * obj["heads"], nbody)
    mask = mask.view(obj["layers"], obj["heads"], nbody)
    return comp._layout(mask, obj["ntail"], steps, tstep, obj["heads"], comp.var)


def patch_slots(comp, obj):
    """(layer, kind, token) for every stored index, decoded through the same layout the decoder builds."""
    layout = layout_of(comp, obj)
    out = []
    for code in obj["patch"]["idx"].tolist():
        b, row = divmod(code, BASE)
        l, j = divmod(b, 2)
        out.append((l, j, int(obj["nsink"] + layout[l][j]["rows"][row])))
    return out


def row_index(layout, l, j, head, tok):
    rec = layout[l][j]
    hit = ((rec["head"] == head) & (rec["rows"] == tok - SINK)).nonzero().squeeze(1)  # rows are body-relative
    assert hit.numel() == 1
    return int(hit[0])


def slot_error(out, kv, l, h, j, tok):
    return float((out[l][j][0, h, tok].float() - kv[l][j][0, h, tok].float()).pow(2).sum())


def assert_same(a, b, path="object"):
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        for k in a:
            assert_same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape, path
        assert torch.equal(a, b), path
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{path}[{i}]")
    else:
        assert a == b, path


# 1. KVH_PATCH_FRAC=0 is v10, field by field, byte for byte and in the reconstruction.
def test_zero_patch_is_v10(tmp_path, monkeypatch):
    comp = build(tmp_path, monkeypatch, frac=0.0, keep=0.3, step=(0.01, 0.01), tailstep=0.5)
    kv = make_kv(seed=1)
    obj14 = compress(comp, kv)
    assert "patch" not in obj14
    comp10 = v10.KVCompressor(None, None)
    obj10 = compress(comp10, kv)
    assert_same(obj10, obj14)
    assert saved(obj10) == saved(obj14)
    out10, out14 = comp10.decompress(obj10), comp.decompress(obj14)
    for a, b in zip(out10, out14):
        for i in range(3):
            assert torch.equal(a[i], b[i])


def test_zero_patch_ignores_patch_median(tmp_path, monkeypatch):
    comp = build(tmp_path, monkeypatch, frac=0.0)
    monkeypatch.setenv("KVH_PATCH_MEDIAN", "not-a-number")
    comp.seen = scores_for()
    obj = comp.compress(make_kv(), None, {})
    assert "patch" not in obj


# 2. A known high-error slot is found, capped, gated by the median and repaired.
def test_high_error_slot_is_patched_and_error_drops(tmp_path, monkeypatch):
    store = basis_store(low_var=True)
    comp = build(tmp_path, monkeypatch, frac=0.02, median=12.0, store=store)
    spike = (1, 1, 0, 150, D - 1, 1000.0)
    kv = make_spiked_kv(comp, [spike])
    obj = compress(comp, kv)
    assert "patch" in obj, "the constructed outlier must survive the median gate"
    idx = obj["patch"]["idx"]
    assert idx.dtype == torch.int32 and idx.numel() == 1
    assert obj["patch"]["q"].dtype == torch.uint8
    assert int(obj["patch"]["q"].numel()) == (int(idx.numel()) * D + 1) // 2
    assert obj["patch"]["scale"].dtype == torch.float16 and bool(torch.isfinite(obj["patch"]["scale"]).all())
    assert patch_slots(comp, obj) == [(1, 0, 150)]
    assert comp._patch_stats["rows"] == 1 and comp._patch_stats["residual_rel"] < 0.01
    # the codec's own cap rule, counted on the original non-sink slots
    assert comp._patch_stats["cap"] == round(0.02 * 2 * L * H * (N - SINK))

    off = build(tmp_path, monkeypatch, frac=0.0, store=store, tag="off")
    out_off = off.decompress(compress(off, kv))
    out_on = comp.decompress(obj)
    l, h, j, tok = 1, 1, 0, 150
    e_off, e_on = slot_error(out_off, kv, l, h, j, tok), slot_error(out_on, kv, l, h, j, tok)
    ref = kv[l][j][0, h, tok].float().pow(2).sum()
    assert e_on < 0.1 * e_off, (e_on, e_off)
    assert e_on / ref < 0.01
    # untouched rows are unchanged, so the patch is local
    other = (0, 0, 1, 50)
    assert slot_error(out_on, kv, *other) == slot_error(out_off, kv, *other)


def test_cap_binds_before_the_median(tmp_path, monkeypatch):
    comp = build(tmp_path, monkeypatch, frac=0.02, median=0.5)
    obj = compress(comp, make_kv(seed=2))
    cap = round(0.02 * 2 * L * H * (N - SINK))
    idx = obj["patch"]["idx"]
    assert int(idx.numel()) == cap, (int(idx.numel()), cap)
    assert comp._patch_stats["candidates"] == 2 * L * H * (N - SINK - TAIL)
    assert bool((idx[1:] > idx[:-1]).all()) and int(idx.min()) >= 0


def test_median_gate_can_select_nothing(tmp_path, monkeypatch):
    comp = build(tmp_path, monkeypatch, frac=0.02, median=1e9)
    obj = compress(comp, make_kv(seed=3))
    assert "patch" not in obj
    assert comp._patch_stats is None


def test_tail_rows_are_never_candidates(tmp_path, monkeypatch):
    store = basis_store(low_var=True)
    spike = (0, 0, 0, N - 1, D - 1, 1000.0)  # the outlier sits in the forced tail
    comp = build(tmp_path, monkeypatch, frac=0.02, store=store)
    obj = compress(comp, make_spiked_kv(comp, [spike]))
    assert "patch" not in obj, "a tail outlier must not create a patch row"
    # the same spike on a body token is selected, and no stored index points into the tail
    comp = build(tmp_path, monkeypatch, frac=0.02, store=store, tag="body")
    body_spike = (0, 0, 0, 150, D - 1, 1000.0)
    obj = compress(comp, make_spiked_kv(comp, [body_spike]))
    slots = patch_slots(comp, obj)
    assert slots == [(0, 0, 150)]
    assert all(tok < N - TAIL for _, _, tok in slots)


# 3. Storage format: 4-bit round trip, save/load, and the real bytes the patch adds.
def test_patch_quant_roundtrip():
    r = torch.stack([torch.linspace(-1, 1, D), torch.zeros(D), torch.randn(D) * 3])
    packed, scale, again = v14.patch_quant(r, D)
    assert packed.dtype == torch.uint8 and scale.dtype == torch.float16
    assert int(packed.numel()) == (r.shape[0] * D + 1) // 2
    assert torch.equal(again, v14.patch_dequant(packed, scale, r.shape[0], D, "cpu"))
    assert bool(((again - r).abs() <= scale.float()[:, None] / 2 + 1e-7).all())
    zero = v14._unpack4(packed[D // 2:D], D, "cpu")  # row 1 is all zero: eight nibbles of 8
    assert int(scale[1].item()) == 0 and bool((zero == 8).all())
    with pytest.raises(ValueError):
        v14.patch_quant(torch.tensor([[float("nan"), 0.0]]), 2)


def test_patch_survives_torch_save_and_bytes_are_counted(tmp_path, monkeypatch):
    store = basis_store(low_var=True)
    spike = (2, 0, 1, 120, D - 1, 900.0)
    off = build(tmp_path, monkeypatch, frac=0.0, store=store, tag="off")
    kv = make_spiked_kv(off, [spike])
    obj_off = compress(off, kv)
    on = build(tmp_path, monkeypatch, frac=0.02, store=store, tag="on")
    obj_on = compress(on, kv)
    rows = int(obj_on["patch"]["idx"].numel())
    assert rows == 1
    floor = rows * (D // 2 + 2 + 4)  # packed nibbles + fp16 scale + int32 index, before tensor headers
    assert len(saved(obj_on)) - len(saved(obj_off)) >= floor
    again = torch.load(io.BytesIO(saved(obj_on)), weights_only=False)
    a, b = on.decompress(obj_on), on.decompress(again)
    for x, y in zip(a, b):
        for i in range(3):
            assert torch.equal(x[i], y[i])


# 4. Every bad metadata field fails closed.
def patched_obj(tmp_path, monkeypatch):
    store = basis_store(low_var=True)
    comp = build(tmp_path, monkeypatch, frac=0.02, store=store)
    spikes = [(0, 0, 0, 100, D - 1, 1000.0), (2, 1, 1, 200, D - 2, 800.0)]
    obj = compress(comp, make_spiked_kv(comp, spikes))
    assert int(obj["patch"]["idx"].numel()) == 2
    return comp, obj


@pytest.mark.parametrize("mutate", [
    lambda p: p.update(q=p["q"][:-1]),
    lambda p: p.update(q=torch.cat([p["q"], p["q"][:1]])),
    lambda p: p.update(idx=p["idx"].to(torch.int64)),
    lambda p: p.update(idx=p["idx"][None]),
    lambda p: p.update(idx=torch.stack([p["idx"], p["idx"]])),
    lambda p: p.update(scale=p["scale"][:1]),
    lambda p: p.update(scale=torch.cat([p["scale"], p["scale"]])),
    lambda p: p.update(scale=torch.tensor([float("nan"), 1.0], dtype=torch.float16)),
    lambda p: p.update(scale=torch.tensor([float("inf"), 1.0], dtype=torch.float16)),
    lambda p: p.update(scale=torch.tensor([-1.0, 1.0], dtype=torch.float16)),
    lambda p: p.update(idx=torch.tensor([p["idx"][0], p["idx"][0]], dtype=torch.int32)),
    lambda p: p.update(idx=p["idx"].flip(0)),
    lambda p: p.update(idx=torch.tensor([-1, 0], dtype=torch.int32)),
    lambda p: p.update(idx=torch.tensor([2 * L * BASE, 0], dtype=torch.int32)),
    lambda p: p.update(extra=torch.zeros(1)),
    lambda p: p.update(q=torch.cat([(p["q"][:1] & 15), p["q"][1:]])),  # low nibble 0 is not a stored code
])
def test_bad_patch_metadata_fails_closed(tmp_path, monkeypatch, mutate):
    comp, obj = patched_obj(tmp_path, monkeypatch)
    bad = torch.load(io.BytesIO(saved(obj)), weights_only=False)
    mutate(bad["patch"])
    with pytest.raises(ValueError):
        comp.decompress(bad)


def test_patch_index_out_of_range_row_and_tail_fail(tmp_path, monkeypatch):
    comp, obj = patched_obj(tmp_path, monkeypatch)
    layout = layout_of(comp, obj)
    row = row_index(layout, 0, 0, 0, N - 1)  # a real tail row of block (0, K)
    for idx in (torch.tensor([row, int(obj["patch"]["idx"][1])], dtype=torch.int32),
                torch.tensor([0, BASE + 10 ** 6], dtype=torch.int32)):
        bad = torch.load(io.BytesIO(saved(obj)), weights_only=False)
        bad["patch"]["idx"] = idx
        with pytest.raises(ValueError, match="sink, tail or uncoded|outside block"):
            comp.decompress(bad)


def test_decoder_config_must_match_the_patch(tmp_path, monkeypatch):
    comp, obj = patched_obj(tmp_path, monkeypatch)
    no = build(tmp_path, monkeypatch, frac=0.0, tag="dec0")
    with pytest.raises(ValueError, match="KVH_PATCH_FRAC is 0"):
        no.decompress(obj)
    tiny = build(tmp_path, monkeypatch, frac=0.0001, tag="dec1")
    with pytest.raises(ValueError, match="more than the .* cap"):
        tiny.decompress(obj)


def test_fresh_decoder_needs_no_model_or_prefill(tmp_path, monkeypatch):
    comp, obj = patched_obj(tmp_path, monkeypatch)
    dec = v14.KVCompressor(None, None)  # the judge's second process: no model, no prefill, only the saved bytes
    assert dec.seen == {} and dec._B is None
    a, b = comp.decompress(obj), dec.decompress(torch.load(io.BytesIO(saved(obj)), weights_only=False))
    for x, y in zip(a, b):
        for i in range(3):
            assert torch.equal(x[i], y[i])


def test_patch_is_a_dict(tmp_path, monkeypatch):
    comp, obj = patched_obj(tmp_path, monkeypatch)
    bad = torch.load(io.BytesIO(saved(obj)), weights_only=False)
    bad["patch"] = torch.zeros(1)
    with pytest.raises(ValueError):
        comp.decompress(bad)


# 5. Config guards.
def test_layer_unit_and_bad_knobs_are_rejected(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="head-unit"):
        build(tmp_path, monkeypatch, frac=0.01, unit="layer")
    build(tmp_path, monkeypatch, frac=0.0, unit="layer", tag="layer_off")  # v10 behaviour stays available
    with pytest.raises(ValueError, match="KVH_PATCH_FRAC"):
        build(tmp_path, monkeypatch, frac=1.5, tag="bad_frac")
    with pytest.raises(ValueError, match="KVH_PATCH_MEDIAN"):
        build(tmp_path, monkeypatch, frac=0.01, median=0.0, tag="bad_median")


# 6. F1: the fp16 scale must cover maxabs after rounding, including subnormal and underflow.
def test_patch_quant_covers_fp16_scale_rounding():
    # The reviewer's counterexample: maxabs/7 rounds down to 2 subnormals, 7*scale < maxabs, the old code clamped
    # the code to 7 and broke the bound. Every value here must now quantise inside the bound.
    for m in (1.0066891036331072e-6, 4.2e-7, 3.0e-8, 1e-9, 1e-12, 1e-3, 1.0):
        r = torch.full((1, D), m)
        packed, scale, again = v14.patch_quant(r, D)
        assert scale.dtype == torch.float16 and bool(torch.isfinite(scale).all()), m
        assert torch.equal(again, v14.patch_dequant(packed, scale, 1, D, "cpu")), m
        assert bool(((again - r).abs() <= scale.float()[:, None] * (0.5 + 1e-6)).all()), m


def test_patch_quant_logspaced_tiny_residuals():
    for m in torch.logspace(-12, 0, 25).tolist():
        r = torch.linspace(-1.0, 1.0, D).view(1, D) * m
        packed, scale, again = v14.patch_quant(r, D)
        assert bool(torch.isfinite(scale).all()), m
        assert torch.equal(again, v14.patch_dequant(packed, scale, 1, D, "cpu")), m
        assert bool(((again - r).abs() <= scale.float()[:, None] * (0.5 + 1e-6)).all()), m


def test_patch_quant_rejects_nonfinite():
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            v14.patch_quant(torch.full((1, D), bad), D)


def test_tiny_residual_full_compress_regression(tmp_path, monkeypatch):
    # One coded body row's y is ~1.0e-6, the magnitude where fp16 rounds maxabs/7 down; every other row is ~1e-10
    # in y, so the target dominates the scores. The old encoder raised "exceeded its rounding bound" here.
    comp = build(tmp_path, monkeypatch, frac=0.02, median=12.0)
    B, _ = comp._dev("cpu")
    target = 1.0066891036331072e-6
    g = torch.Generator().manual_seed(11)
    cos, sin = v10.rope_cos_sin(N, D, "cpu")
    kv = []
    for l in range(L):
        out = []
        for j in (0, 1):
            raw = torch.randn(N, H, D, generator=g) * 1e-16
            if (l, j) == (0, 0):
                raw[150, 0] = 1e-6 * target * B[0, 0, 0][:, 0]  # y = target * e_0 for (layer 0, head 0, K)
            out.append(raw)
        kv.append((v10.rope(out[0], cos, sin).transpose(0, 1)[None].bfloat16(),
                   out[1].transpose(0, 1)[None].bfloat16()))
    obj = compress(comp, kv)
    assert "patch" in obj
    assert (0, 0, 150) in patch_slots(comp, obj)
    out = comp.decompress(obj)
    assert all(bool(torch.isfinite(x[0]).all()) and bool(torch.isfinite(x[1]).all()) for x in out)


# 7. F3: an odd rows*dv leaves one padding nibble, which must be zero and is checked.
def test_patch_quant_odd_dv_chunks_stay_byte_aligned():
    r = torch.randn(v14.PATCH_CHUNK + 1, 3)  # two chunks, 6147 nibbles: the last high nibble is padding
    packed, scale, again = v14.patch_quant(r, 3)
    assert int(packed.numel()) == (r.shape[0] * 3 + 1) // 2
    assert int(packed[-1]) >> 4 == 0
    assert torch.equal(again, v14.patch_dequant(packed, scale, r.shape[0], 3, "cpu"))
    assert bool(((again - r).abs() <= scale.float()[:, None] * (0.5 + 1e-6)).all())


def test_odd_row_dv_padding_is_checked(tmp_path, monkeypatch):
    comp = build(tmp_path, monkeypatch, frac=0.02)
    rec = dict(rows=torch.arange(2), body=torch.ones(2, dtype=torch.bool),
               cmask=torch.ones(2, 3, dtype=torch.bool))
    layout = [[rec, dict(rec)]]  # one layer, K and V blocks; only block 0 is used by the index
    scale = torch.tensor([1.0], dtype=torch.float16)
    good = dict(idx=torch.tensor([0], dtype=torch.int32), q=torch.tensor([0x88, 0x08], dtype=torch.uint8),
                scale=scale)
    got = comp._read_patch(dict(nsink=SINK, patch=good), layout, 1, 1, 100, 3, "cpu")
    assert list(got) == [0] and torch.equal(got[0][0], torch.tensor([0]))
    bad = dict(good, q=torch.tensor([0x88, 0x18], dtype=torch.uint8))  # nonzero padding nibble
    with pytest.raises(ValueError, match="padding"):
        comp._read_patch(dict(nsink=SINK, patch=bad), layout, 1, 1, 100, 3, "cpu")
