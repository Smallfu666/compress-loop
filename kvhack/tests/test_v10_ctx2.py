import hashlib

import pytest
import torch

from test_pack_v10 import pack
from test_v10_pack2 import check_cache
from test_v10_pred import D, H, L, case, compress, fit_pred, probe, serialize, standalone_roundtrip, v10


def test_726_packed_bytes(case, tmp_path):
    paths, packed, _, _ = case
    weights = tmp_path / "weights.pt"
    fit_pred.main([*paths, "--layers", "independent", "--out", str(weights)])
    bundle = torch.load(weights, weights_only=True)
    for w in bundle["variants"]["independent"]["weights"].values():
        w.zero_()
        w[0] = 1
        w[-1] = 0.25
    torch.save(bundle, weights)
    args = ["--pred", str(weights)]
    flags = ["KVH_PRED=ctx", "KVH_PACK2=1"]
    codec = packed("control", args, flags).KVCompressor(None, None)
    n = 132
    values = (torch.arange(n)[:, None] + torch.arange(D)) % 2 * 2 - 1
    v = values.expand(1, H, n, D).bfloat16().clone()
    v[:, :, :4] = 0
    kv = [(torch.zeros_like(v), v) for _ in range(L)]
    scores = {l: (torch.arange(n) * L * H + l * H + torch.arange(H)[:, None]).float() for l in range(L)}
    archive = compress(codec, kv, scores)
    assert list(archive) == ["pack2"]
    blob = archive["pack2"]
    assert blob.dtype == torch.uint8 and blob.shape == (blob.untyped_storage().nbytes(),)
    # Captured from the pre-c28 packer with the independent predictor and archive tables.
    digest = "0d497dd9fdb3af6a250caf2836ffd99ec0affd89b780bc61f895a842051ae2b1"
    assert hashlib.sha256(blob.numpy().tobytes()).hexdigest() == digest


def ctx_flags(u_bins, scale_bins):
    return ["KVH_PRED=ctx", "KVH_PACK2=1", f"KVH_CTX_BUCKETS={u_bins}", f"KVH_CTX_SCALE_BUCKETS={scale_bins}"]


@pytest.mark.parametrize(("previous", "u_bins", "scale_bins"),
                         [(True, 8, 1), (True, 16, 1), (True, 16, 4), (False, 32, 2)])
def test_packed_processes(case, tmp_path, previous, u_bins, scale_bins):
    paths, packed, (kv, scores, _), _ = case
    weights = tmp_path / "weights.pt"
    mode = "previous" if previous else "independent"
    fit_pred.main([*paths, "--layers", mode, "--ctx-scale", "--out", str(weights)])
    args = ["--pred", str(weights)] + (["--pred-previous-layer"] if previous else [])
    mod = packed("ctx", args, ctx_flags(u_bins, scale_bins))
    obj, restored = standalone_roundtrip(tmp_path / "ctx", kv, scores)
    fields = mod._unpack2_blob(obj["pack2"])
    assert fields["ctx_spec"] == (previous, u_bins, scale_bins)
    assert fields["rans"]["freq"].shape == (50 * u_bins * scale_bins, 64)
    plain = packed("plain", []).KVCompressor(None, None)
    check_cache(plain.decompress(compress(plain, kv, scores)), restored)
    if u_bins != 8:
        other = packed("other", args, ctx_flags(8, 1)).KVCompressor(None, None)
        with pytest.raises(ValueError, match="matching ctx"):
            other.decompress(obj)


def test_previous_source_and_scale_boundaries(monkeypatch):
    monkeypatch.setattr(v10, "CTX_U_BUCKETS", 16)
    monkeypatch.setattr(v10, "CTX_SCALE_BUCKETS", 4)
    src, key = (0, 1, 0), (1, 1, 0)
    cols = {src: torch.tensor([0]), key: torch.tensor([0, 2])}
    w = torch.tensor([[1, -1], [0, 0], [0, 0]], dtype=torch.double)
    # Strength is (|source| + presence) / 2. These weights recover |source|.
    mad = torch.tensor([[-1, -1], [2, 2]], dtype=torch.double)
    state = v10.PredState(6, dict(previous=True, order="VK", cols=cols, weights={key: w}, ctx_scale={key: mad}))
    state.remember(src, torch.tensor([0, 2, 3, 4, 5]), torch.tensor([[0.125], [0.25], [0.5], [1.], [9.]]))
    state.layer(1)
    got = state.contexts(key, torch.arange(6), torch.ones(6), 3)
    assert got.tolist() == [[32, 0, 32], [0, 0, 0], [37, 0, 29], [42, 0, 26], [51, 0, 19], [63, 0, 7]]


def test_scale_fit_uses_decoded_present_sources(monkeypatch):
    monkeypatch.setattr(v10, "TAIL", 2)
    pos = torch.arange(4, 20)
    decoded = 1.5 * (pos % 7 - 3).float()
    strength = (decoded.abs() + 1) / 2
    error = 0.25 + 0.5 * strength
    target = decoded * 0.5 + error * ((pos % 2) * 2 - 1)
    source = probe.Head(pos, (decoded + 0.375).expand(2, -1).unsqueeze(-1))
    # The last target has no source at its token position.
    extended = torch.cat((target, torch.tensor([1000.])))
    other = probe.Head(torch.cat((pos, torch.tensor([25]))), extended.expand(2, -1).unsqueeze(-1))
    key = (0, 1, 1)
    cols = {(0, j, h): torch.tensor([0]) for j in (0, 1) for h in (0, 1)}
    pred = dict(order="VK", previous=False, cols=cols, weights={key: torch.tensor([[0.5], [0], [0]]).half()})
    fitted = fit_pred.fit_ctx_scale([probe.Segment(64, [[source, other]])], torch.ones(1, 2, 2, 1), pred)
    design = torch.stack((torch.ones_like(strength), strength), 1).double()
    gram = design.T @ design
    gram.diagonal().add_(gram.diagonal().mean() * probe.RIDGE)
    expected = torch.linalg.solve(gram, design.T @ error[:, None].double()).half()
    assert torch.equal(fitted[key], expected)


def test_fp16_storage_fallback(case, tmp_path, monkeypatch):
    paths, packed, (kv, scores, _), _ = case
    weights = tmp_path / "weights.pt"
    fit_pred.main([*paths, "--layers", "previous", "--ctx-scale", "--out", str(weights)])
    args = ["--pred", str(weights), "--pred-previous-layer"]
    flags = ctx_flags(16, 2)
    dense = packed("dense", args, flags).KVCompressor(None, None)
    size = (tmp_path / "dense/assets.pt").stat().st_size
    monkeypatch.setattr(pack, "CTX_LIMIT", size - 1)
    compact = packed("compact", args, flags).KVCompressor(None, None)
    path = tmp_path / "compact/assets.pt"
    assert path.stat().st_size < size
    assert "deflated_weights" in torch.load(path, weights_only=True)["pred"]
    for k, w in dense.pred["weights"].items():
        assert torch.equal(w.view(torch.int16), compact.pred["weights"][k].view(torch.int16))
    archive, decoded = standalone_roundtrip(tmp_path / "compact", kv, scores)
    assert serialize(compress(dense, kv, scores)) == serialize(archive)
    plain = packed("plain", []).KVCompressor(None, None)
    check_cache(plain.decompress(compress(plain, kv, scores)), decoded)
    saved = path.read_bytes()
    monkeypatch.setattr(pack, "CTX_LIMIT", len(saved) - 1)
    with pytest.raises(SystemExit, match="over the"):
        packed("compact", args, flags)
    assert path.read_bytes() == saved


def synthetic_sample(seed, n):
    g = torch.Generator().manual_seed(seed)
    common = torch.randn(n, 1, D, generator=g)
    heads = torch.randn(n, H, D, generator=g)
    amp = 0.3 + 1.5 * torch.randint(2, (n, 1, 1), generator=g)
    salience = torch.randn(1, n, generator=g)
    trig = v10.rope_cos_sin(n, D, "cpu")
    kv, scores = [], {}
    for l in range(L):
        v = 0.65 * common + 0.65 * heads + 0.35 * torch.randn(n, H, D, generator=g)
        k = 0.8 * v + 0.4 * torch.randn(n, H, D, generator=g)
        kv.append(tuple(t.transpose(0, 1)[None].bfloat16() for t in (v10.rope(amp * k, *trig), amp * v)))
        scores[l] = salience + 0.6 * torch.randn(H, n, generator=g)
    return kv, scores


def test_synthetic_bucket_grid(case, tmp_path, monkeypatch):
    paths, packed, _, var = case
    basis, _ = probe.vq.basis_from_store(paths[1], "cpu")
    selector = probe.KVzapSelection(torch.load(paths[3], weights_only=True))
    training = []
    for seed in range(6):
        kv, selector.seen = synthetic_sample(seed, 1024)
        training.append(probe.selected_coefficients(kv, selector, basis))
    monkeypatch.setattr(probe, "collect_wikitext", lambda *args: (training, var, "", ""))
    weights = tmp_path / "weights.pt"
    fit_pred.main([*paths, "--layers", "both", "--ctx-scale", "--out", str(weights)])
    plain = packed("plain", []).KVCompressor(None, None)
    args = ["--pred", str(weights)]
    control = packed("control", args, ctx_flags(8, 1)).KVCompressor(None, None)
    samples = []
    for n in (4096, 8192, 16384):
        kv, scores = synthetic_sample(n + 228, n)
        expected = plain.decompress(compress(plain, kv, scores))
        obj = compress(control, kv, scores)
        check_cache(expected, control.decompress(obj))
        samples.append((kv, scores, expected, len(serialize(obj))))
    grid = [(8, 1), (16, 1), (32, 1), (8, 2), (16, 2), (16, 4)]
    sizes = {}
    for u, s in grid:
        codec = packed(f"ctx_{u}_{s}", [*args, "--pred-previous-layer"], ctx_flags(u, s)).KVCompressor(None, None)
        sizes[u, s] = []
        for kv, scores, expected, _ in samples:
            obj = compress(codec, kv, scores)
            check_cache(expected, codec.decompress(obj))
            sizes[u, s].append(len(serialize(obj)))
    best = min(grid[1:], key=lambda k: (sum(sizes[k]), k[0] * k[1]))
    print("Synthetic 4k/8k/16k archive bytes, 726:", [s[-1] for s in samples], "previous:", sizes, "shortlist:", best)
