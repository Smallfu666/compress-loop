import hashlib

import pytest
import torch

from test_v10_ctx2 import ctx_flags
from test_pack_v10 import load, pack
from test_v10_ctx3 import temporal_sample
from test_v10_pack2 import check_cache
from test_v10_pred import D, H, L, case, compress, fit_pred, probe, serialize, standalone_roundtrip, v10


@pytest.mark.parametrize("previous,buckets,scale,passes,digest", [
    (False, 8, 1, 1, "0d497dd9fdb3af6a250caf2836ffd99ec0affd89b780bc61f895a842051ae2b1"),
    (True, 16, 2, 1, "166d799134752adfaf43116ca4ebebc9d6abb3af71a2db8fd743c165a22452e7"),
    (True, 16, 1, 3, "26d73f97c064dafbbafb75184dcfc5c80cd7d3e546b4f29664f2292cba7fc7fd"),
], ids=["726", "c28", "c29"])
def test_default_fingerprint(case, tmp_path, previous, buckets, scale, passes, digest):
    paths, packed, _, _ = case
    weights = tmp_path / "temporal.pt"
    mode = "previous" if previous else "independent"
    fit_pred.main([*paths, "--layers", mode, "--ctx-scale", "--ctx-temporal", "linear", "--out", str(weights)])
    bundle = torch.load(weights, weights_only=True)
    pred = bundle["variants"][mode]
    for key, w in pred["weights"].items():
        w.zero_()
        w[0] = 1
        w[-1] = 0.25
        pred["ctx_scale"][key].fill_(0.5)
    pred["ctx_temporal"].fill_(0.5)
    torch.save(bundle, weights)
    n = 132
    signs = (torch.arange(n)[:, None] + torch.arange(D)) % 2 * 2 - 1
    v = signs.expand(1, H, n, D).bfloat16().clone()
    v[:, :, :4] = 0
    kv = [(torch.zeros_like(v), v) for _ in range(L)]
    scores = {l: (torch.arange(n) * L * H + l * H + torch.arange(H)[:, None]).float() for l in range(L)}
    args = ["--pred", str(weights)] + (["--pred-previous-layer"] if previous else [])
    flags = ctx_flags(buckets, scale) + [f"KVH_CTX_PASSES={passes}"]
    for extra in ([], ["KVH_CTX_MODEL=archive", "KVH_SIDE=0"]):
        codec = packed("control", args, flags + extra).KVCompressor(None, None)
        blob = compress(codec, kv, scores)["pack2"]
        assert hashlib.sha256(blob.numpy().tobytes()).hexdigest() == digest


@pytest.mark.parametrize("param,side,passes,scale", [(True, False, 1, True), (False, True, 2, False),
                                                     (True, True, 3, False), (True, True, 2, True)])
def test_packed_processes(case, tmp_path, param, side, passes, scale):
    paths, packed, (kv, scores, _), _ = case
    weights = tmp_path / "previous.pt"
    fit_pred.main([*paths, "--layers", "previous", *(["--ctx-scale"] if scale else []), "--out", str(weights)])
    args = ["--pred", str(weights), "--pred-previous-layer"]
    if passes > 1:
        temporal = tmp_path / "temporal.pt"
        fit_pred.main([*paths, "--layers", "previous", "--temporal-from", str(weights),
                       "--ctx-temporal", "linear", "--out", str(temporal)])
        args += ["--ctx-temporal-from", str(temporal)]
    flags = ctx_flags(16, 1) + [f"KVH_CTX_PASSES={passes}", f"KVH_SIDE={int(side)}"]
    if param:
        flags.append("KVH_CTX_MODEL=param")
    mod = packed("candidate", args, flags)
    assert ("ctx_scale" in mod.KVCompressor(None, None).pred) == scale
    archive, decoded = standalone_roundtrip(tmp_path / "candidate", kv, scores)
    fields = mod._unpack2_blob(archive["pack2"])
    assert ("side" in fields) == side
    stream = fields["rans"]
    assert ("freq" not in stream) == param
    if side:
        assert stream.get("lanes", stream["states"].numel()) < 32
    if param:
        assert stream["param"].nbytes == 2 * v10.NGRP
    plain = packed("plain", []).KVCompressor(None, None)
    check_cache(plain.decompress(compress(plain, kv, scores)), decoded)


def test_synthetic_grid(case, tmp_path, monkeypatch):
    paths, packed, _, var = case
    basis, _ = probe.vq.basis_from_store(paths[1], "cpu")
    selector = probe.KVzapSelection(torch.load(paths[3], weights_only=True))
    training = []
    for seed in range(6):
        kv, selector.seen = temporal_sample(seed, 1024)
        training.append(probe.selected_coefficients(kv, selector, basis))
    monkeypatch.setattr(probe, "collect_wikitext", lambda *args: (training, var, "", ""))
    weights = tmp_path / "weights.pt"
    fit_pred.main([*paths, "--layers", "previous", "--ctx-temporal", "linear", "--out", str(weights)])
    plain = packed("plain", []).KVCompressor(None, None)
    samples = []
    for n in (4096, 8192, 16384):
        kv, scores = temporal_sample(2910 + n, n)
        samples.append((kv, scores, plain.decompress(compress(plain, kv, scores))))
    sizes = {}
    for passes in (1, 2, 3):
        for model, side in (("archive", 0), ("archive", 1), ("param", 0), ("param", 1)):
            flags = [*ctx_flags(16, 1), f"KVH_CTX_PASSES={passes}", f"KVH_CTX_MODEL={model}", f"KVH_SIDE={side}"]
            codec = packed("grid", ["--pred", str(weights), "--pred-previous-layer"], flags).KVCompressor(None, None)
            sizes[passes, model, side] = row = []
            for kv, scores, expected in samples:
                obj = compress(codec, kv, scores)
                check_cache(expected, codec.decompress(obj))
                row.append(len(serialize(obj)))
            print(f"c30 grid passes={passes} model={model} side={side} bytes={row} total={sum(row)}", flush=True)
    for passes in (1, 2, 3):
        assert sum(sizes[passes, "param", 0]) < sum(sizes[passes, "archive", 0])
        assert sum(sizes[passes, "archive", 1]) < sum(sizes[passes, "archive", 0])


def test_side_fake_36_layers(tmp_path):
    layers, heads, dim, n = 36, 8, 128, 128
    shape = (layers, 2, heads, dim)
    klt, kvzap, weights = (tmp_path / name for name in ("klt.pt", "kvzap.pt", "weights.pt"))
    torch.save(dict(head_all=(torch.eye(dim).expand(*shape, dim), torch.ones(shape))), klt)
    torch.save(dict(w=torch.ones(layers, heads, dim), b=torch.zeros(layers, heads)), kvzap)
    cols, blocks = {}, {}
    for l in range(layers):
        for j in (1, 0):
            for h in range(heads):
                key = (l, j, h)
                cols[key] = torch.arange(4)
                sources = v10.pred_sources(key, "VK", True)
                if sources:
                    blocks[key] = torch.full((5 * len(sources) + 1, 4), 0.125, dtype=torch.float16)
    pred = dict(order="VK", previous=True, cols=cols, weights=blocks)
    torch.save(dict(variants=dict(previous=pred), klt_sha256=pack.sha256(klt), kvzap_sha256=pack.sha256(kvzap)), weights)
    g = torch.Generator().manual_seed(3036)
    kv = [tuple(torch.randn(1, heads, n, dim, generator=g).bfloat16() for _ in range(2)) for _ in range(layers)]
    scores = {l: torch.randn(heads, n, generator=g) for l in range(layers)}
    sizes = []
    for side in (0, 1):
        dst = tmp_path / f"layers_{side}"
        pack.main(["--klt", str(klt), "--kvzap", str(kvzap), "--unit", "head", "--fit", "all",
                   "--out-dir", str(dst), "--pred", str(weights), "--pred-previous-layer", *ctx_flags(16, 1),
                   "KVH_KEEP=0.2", "KVH_STEP_K=1.6", "KVH_STEP_V=1.5", "KVH_TAIL=8", f"KVH_SIDE={side}"])
        mod = load(dst / "compress.py", "layers")
        codec = mod.KVCompressor(None, None)
        obj = compress(codec, kv, scores)
        decoded = codec.decompress(obj)
        if side:
            check_cache(reference, decoded)
        else:
            reference = decoded
        wire = mod._unpack2_blob(obj["pack2"])
        state = wire["rans"]["states"].nbytes
        headers = mod._nbytes(wire["mu"]) + mod._nbytes(wire.get("s")) + mod._nbytes(wire["sink"])
        sizes.append(len(serialize(obj)))
        print(f"c30 fake 36 layers side={side} archive={sizes[-1]} means/scales/sinks={headers} states={state}")
    assert sizes[1] < sizes[0]


def test_param_cdf_and_literals():
    freq = v10._param_tables()
    assert freq.device.type == "cpu" and freq.dtype == torch.int16
    assert (freq > 0).all() and (freq.sum(1) == 4096).all()
    normal = freq.view(3, 32, v10.PARAM_LOCATIONS, 64)[0, 16]
    # A half-step mean gives zero and one equal mass (within integer normalization).
    half = normal[v10.PARAM_ZERO + 8]
    assert abs(int(half[31]) - int(half[32])) < 64
    assert normal[-1, -1] > 1000 and normal[v10.PARAM_ZERO, -1] == 1
    q = torch.tensor([-32768, -32, *range(-31, 32), 32, 32767], dtype=torch.int16).repeat(16)
    loc = v10._param_location(torch.linspace(-40, 40, len(q)))
    ids = (torch.arange(len(q)) % 50 * v10.PARAM_GROUP_STRIDE + (torch.arange(len(q)) % 33) * 1024 + loc).int()
    cost = (-256 * (freq.float() / 4096).log2()).round().short().flatten()
    wire = v10._param_encode([q], [ids], freq, cost)
    assert sorted(wire["esc"].tolist()) == sorted(q[q.int().abs() > 31].tolist())
    reader = v10.ContextQueues(wire, freq)
    assert torch.equal(torch.cat([reader.take(chunk) for chunk in ids.split(137)]), q)
    assert torch.equal(reader.cursor, reader.ends)


def test_param_context_features(monkeypatch):
    monkeypatch.setattr(v10, "CTX_MODEL", "param")
    src, key = (0, 1, 0), (0, 0, 0)
    cols = {src: torch.tensor([0]), key: torch.tensor([1])}
    w = torch.tensor([[1.], [0.], [0.125]], dtype=torch.float64)
    pred = dict(order="VK", previous=False, cols=cols, weights={key: w})
    state = v10.PredState(4, pred)
    pos = torch.arange(4)
    step = torch.tensor([1., 0.5, 1., 1.])
    state.remember(src, pos[:2], torch.tensor([[0.25], [0.5]]))
    for with_scale in (False, True):
        if with_scale:
            pred["ctx_scale"] = {key: torch.tensor([[0.25], [0.5]], dtype=torch.float64)}
        ids, prediction = state.contexts(key, pos, step, 2, with_prediction=True)
        loc, scale, group = v10._param_parts(ids)
        assert (loc[:, 1] - v10.PARAM_ZERO).tolist() == [6, 20, 0, 0]
        assert torch.equal(loc[:, 0], torch.full((4,), v10.PARAM_ZERO))
        assert (group[:, 1] > 0).tolist() == [with_scale, with_scale, False, False]
        if with_scale:
            assert 0 < scale[0, 1] < scale[1, 1] and torch.count_nonzero(scale) == 2
        before = ids.clone()
        decoded = torch.tensor([[1., 1.], [0., 0.], [2., 2.], [0., 0.]])
        v10._ctx_refine(ids, decoded, prediction, step, 1, torch.tensor([[0.5, 0.5], [1., 1.]]))
        refined, new_scale, _ = v10._param_parts(ids)
        assert (refined[1] - v10.PARAM_ZERO).tolist() == [24, 44]
        assert torch.equal(ids[[0, 2, 3]], before[[0, 2, 3]]) and torch.equal(new_scale, scale)


def test_side_empty_body_and_short_lanes(case):
    _, packed, (kv, scores, _), _ = case
    plain = packed("plain", []).KVCompressor(None, None)
    side = packed("side", [], ["KVH_SIDE=1"]).KVCompressor(None, None)
    for n in (0, 1, 4, 5, 31):
        sample = [(k[:, :, :n], v[:, :, :n]) for k, v in kv]
        seen = {l: values[:, :n] for l, values in scores.items()}
        ref = compress(plain, sample, seen)
        obj = compress(side, sample, seen)
        check_cache(plain.decompress(ref), side.decompress(obj))
        if obj["rans"] is not None:
            assert obj["rans"].get("lanes", obj["rans"]["states"].numel()) < ref["rans"]["states"].numel()


def test_c29_bundle_requires_same_predictor(case, tmp_path):
    paths, packed, _, _ = case
    base, other = (tmp_path / name for name in ("base.pt", "other.pt"))
    fit_pred.main([*paths, "--layers", "previous", "--ctx-temporal", "linear", "--out", str(base)])
    bundle = torch.load(base, weights_only=True)
    weights = bundle["variants"]["previous"]["weights"]
    next(iter(weights.values())).add_(1)
    torch.save(bundle, other)
    with pytest.raises(SystemExit, match="different base predictor"):
        packed("mixed", ["--pred", str(base), "--pred-previous-layer", "--ctx-temporal-from", str(other)],
               [*ctx_flags(16, 1), "KVH_CTX_PASSES=2"])
