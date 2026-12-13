import pytest
import torch

from test_v10_pack2 import check_cache
from test_v10_pred import D, H, L, case, compress, fit_pred, probe, serialize, standalone_roundtrip, v10


def fit_tables(paths, tmp_path):
    weights = tmp_path / "predictor.pt"
    fitted = tmp_path / "fixed.pt"
    fit_pred.main([*paths, "--layers", "independent", "--out", str(weights)])
    fit_pred.main([*paths, "--ctx-from", str(weights), "--out", str(fitted)])
    return fitted


@pytest.mark.parametrize("policy", ["archive", "fixed"])
@pytest.mark.parametrize("pack2", [False, True])
def test_ctx_matches_plain(case, tmp_path, policy, pack2):
    paths, packed, (kv, scores, _), _ = case
    weights = fit_tables(paths, tmp_path)
    plain = packed("plain", []).KVCompressor(None, None)
    flags = ["KVH_PRED=ctx", f"KVH_CTX_TABLES={policy}", f"KVH_PACK2={int(pack2)}"]
    mod = packed("ctx", ["--pred", str(weights)], flags)
    codec = mod.KVCompressor(None, None)
    if pack2:
        obj, decoded = standalone_roundtrip(tmp_path / "ctx", kv, scores)
        obj = mod._unpack2_blob(obj["pack2"])
    else:
        obj = compress(codec, kv, scores)
        decoded = codec.decompress(obj)
    assert obj["pred"] == "ctx"
    assert ("freq" in obj["rans"]) == (policy == "archive")
    assert (codec.ctx_freq is not None) == (policy == "fixed")
    check_cache(plain.decompress(compress(plain, kv, scores)), decoded)


def test_ctx_buckets_and_missing_slots():
    src, key = (0, 1, 0), (0, 1, 1)
    pred = dict(order="VK", previous=False, cols={src: torch.tensor([0]), key: torch.tensor([0, 2])},
                weights={key: torch.tensor([[1., -1.], [0., 0.], [0., 0.]], dtype=torch.double)})
    state = v10.PredState(5, pred)
    present = torch.tensor([0, 2, 3, 4])
    state.remember(src, present, torch.tensor([[0.25], [0.375], [0.75], [10.]]))
    pos = torch.arange(5)
    assert not state.contexts(src, pos, torch.ones(5), 3).any()
    got = state.contexts(key, pos, torch.ones(5), 3)
    assert got.tolist() == [[4, 0, 4], [0, 0, 0], [5, 0, 3], [6, 0, 2], [7, 0, 1]]


def test_calibration_matches_deployed_counts(case, tmp_path, monkeypatch):
    paths, packed, (kv, scores, seg), var = case
    weights = fit_tables(paths, tmp_path)
    pred = torch.load(weights, weights_only=True)["variants"]["independent"]
    fitted = fit_pred.fit_ctx_tables([seg], var, pred)
    mod = packed("ctx", ["--pred", str(weights)], ["KVH_PRED=ctx"])
    counts = torch.zeros_like(fitted, dtype=torch.long)
    encode = mod._ctx_encode
    blocks = {}
    remember = mod.PredState.remember

    def capture(symbols, groups, fixed):
        for sy, ids in zip(symbols, groups, strict=True):
            counts.add_(v10._ctx_counts(sy, ids))
        return encode(symbols, groups, fixed)

    def capture_feedback(state, key, pos, decoded):
        blocks[key] = decoded.contiguous().view(torch.uint8).clone()
        remember(state, key, pos, decoded)

    monkeypatch.setattr(mod, "_ctx_encode", capture)
    monkeypatch.setattr(mod.PredState, "remember", capture_feedback)
    obj = compress(mod.KVCompressor(None, None), kv, scores)
    encoder_blocks = blocks.copy()
    blocks.clear()
    mod.KVCompressor(None, None).decompress(obj)
    assert blocks.keys() == encoder_blocks.keys()
    assert all(torch.equal(value, encoder_blocks[k]) for k, value in blocks.items())
    assert torch.equal(v10._ctx_freq(counts, True), fitted)


def test_tiered_steps_shrink_and_row_gains(case, tmp_path):
    paths, packed, (kv, scores, _), _ = case
    weights = fit_tables(paths, tmp_path)
    flags = ["KVH_RND=0.3", "KVH_SHRINK=auto", "KVH_TIERS=0.25:0.7:1.5", "KVH_ROWNORM=1",
             "KVH_NORM_K=head", "KVH_NORM_V=row"]
    plain = packed("plain", [], flags).KVCompressor(None, None)
    ctx = packed("ctx", ["--pred", str(weights)], [*flags, "KVH_PRED=ctx", "KVH_PACK2=1"]).KVCompressor(None, None)
    for n in (3, 257):
        cache = [(k[:, :, :n], v[:, :, :n]) for k, v in kv]
        seen = {l: score[:, :n] for l, score in scores.items()}
        check_cache(plain.decompress(compress(plain, cache, seen)), ctx.decompress(compress(ctx, cache, seen)))


@pytest.mark.parametrize("fixed", [False, True])
def test_ctx_literals_and_unseen_tables(fixed):
    freq = v10._ctx_freq(torch.zeros(v10.CTX_GROUPS, v10.CTX_SYMBOLS, dtype=torch.long), True) if fixed else None
    values = torch.tensor([32767, -32767, -32, -31, 0, 31, 32], dtype=torch.int16).repeat(150117)
    ids = torch.randint(v10.CTX_GROUPS, values.shape, generator=torch.Generator().manual_seed(903)).short()
    chunks, groups = values.split(350003), ids.split(350003)
    stream = v10._ctx_encode(chunks, groups, freq)
    reader = v10.ContextQueues(stream, freq)
    for part, group in zip(chunks, groups):
        assert torch.equal(reader.take(group), part)
    assert torch.equal(reader.cursor, reader.ends)


def test_correlated_archive_smaller_than_int(case, tmp_path, monkeypatch):
    paths, packed, _, var = case
    klt, kvzap = paths[1], paths[3]
    basis, _ = probe.vq.basis_from_store(klt, "cpu")
    selector = probe.KVzapSelection(torch.load(kvzap, weights_only=True))

    def sample(seed, n):
        generator = torch.Generator().manual_seed(seed)
        trig = v10.rope_cos_sin(n, D, "cpu")
        kv, scores = [], {}
        for l in range(L):
            v = torch.randint(2, (n, H, D), generator=generator).float() * 2 - 1
            # V predicts the sign of K. Its magnitude still falls on either side of the first K threshold.
            k = v * (0.2 + 1.2 * torch.randint(2, v.shape, generator=generator))
            kv.append(tuple(t.transpose(0, 1)[None].bfloat16() for t in (v10.rope(k, *trig), v)))
            scores[l] = torch.randn(H, n, generator=generator)
        return kv, scores

    training = []
    for seed in range(6):
        kv, selector.seen = sample(seed, 1024)
        training.append(probe.selected_coefficients(kv, selector, basis))
    monkeypatch.setattr(probe, "collect_wikitext", lambda *args: (training, var, "", ""))
    weights = fit_tables(paths, tmp_path)
    kv, scores = sample(9161, 8192)
    plain = packed("plain", []).KVCompressor(None, None)
    expected = plain.decompress(compress(plain, kv, scores))
    sizes = {}
    for arm in ("int", "archive", "fixed"):
        flags = ["KVH_PRED=int"] if arm == "int" else ["KVH_PRED=ctx", f"KVH_CTX_TABLES={arm}"]
        codec = packed(arm, ["--pred", str(weights)], flags + ["KVH_PACK2=1"]).KVCompressor(None, None)
        obj = compress(codec, kv, scores)
        check_cache(expected, codec.decompress(obj))
        sizes[arm] = len(serialize(obj))
    print(f"8192-token synthetic archive bytes: {sizes}")
    assert max(sizes["archive"], sizes["fixed"]) < sizes["int"], sizes
