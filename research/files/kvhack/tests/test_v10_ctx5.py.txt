import hashlib

import pytest
import torch

from test_v10_ctx2 import ctx_flags
from test_v10_golden import make_kv
from test_v10_pack2 import check_cache
from test_v10_pred import D, H, L, case, compress, fit_pred, serialize, standalone_roundtrip


@pytest.fixture
def previous(case, tmp_path):
    paths, _, _, _ = case
    base, temporal = tmp_path / "previous.pt", tmp_path / "temporal.pt"
    fit_pred.main([*paths, "--layers", "previous", "--out", str(base)])
    fit_pred.main([*paths, "--layers", "previous", "--temporal-from", str(base),
                   "--ctx-temporal", "linear", "--out", str(temporal)])
    return ["--pred", str(base), "--pred-previous-layer", "--ctx-temporal-from", str(temporal)]


@pytest.mark.parametrize("keep", [0.12, 0.14, 0.16, 0.18])
def test_krow_full_matches_plain(case, previous, tmp_path, keep):
    _, packed, _, _ = case
    n, tail = 2048, 128
    kv = make_kv(n, seed=3301, l=L, h=H, d=D)
    generator = torch.Generator().manual_seed(3302)
    scores = {l: torch.randn(H, n, generator=generator) for l in range(L)}
    settings = [f"KVH_KEEP={keep}", f"KVH_TAIL={tail}", "KVH_NORM_K=row"]
    plain = packed("plain", [], [*settings, "KVH_PRED=0", "KVH_PACK2=0"])
    for l, (k, _) in enumerate(kv):
        k[:, :, plain.SINK] = 0
        scores[l][:, plain.SINK] = 100
    codec = plain.KVCompressor(None, None)
    control = compress(codec, kv, scores)
    expected = codec.decompress(control)
    raw, v_norm = control["norm"]
    mask = plain.unpack_mask(control["mask"], L * H, n - plain.SINK)
    assert mask[:, -tail:].all() and mask.sum() == round(keep * mask.numel())
    assert v_norm is None and raw.dtype == torch.int8 and raw.numel() == mask[:, :-tail].sum()
    assert (raw == -128).sum() == L * H and raw.unique().numel() > 2
    for model, side in (("archive", 0), ("param", 1)):
        flags = [*settings, *ctx_flags(16, 1), "KVH_CTX_TABLES=archive", "KVH_CTX_PASSES=3",
                 f"KVH_CTX_MODEL={model}", f"KVH_SIDE={side}"]
        mod = packed(model, previous, flags)
        archive, decoded = standalone_roundtrip(tmp_path / model, kv, scores)
        check_cache(expected, decoded)
        wire = mod._unpack2_blob(archive["pack2"])
        assert wire["ctx_spec"] == (True, 16, 1) and wire["ctx_passes"] == 3
        assert ("freq" in wire["rans"]) == (model == "archive")
        assert wire["ntail"] == tail
        assert torch.equal(mod._decode_mask2(wire["mask"], L * H, n - plain.SINK, tail), mask)
        stored = wire["norm"][0]
        print(f"c33 keep={keep} model={model} side={side} raw={raw.nbytes} stored={stored.nbytes} "
              f"archive={len(serialize(archive))}")
        if side:
            assert stored.nbytes < raw.nbytes
            wire = mod._unpack_side(wire)
        codes, v_norm = wire["norm"]
        assert v_norm is None and codes.dtype == torch.int8 and torch.equal(codes, raw)


def test_c30_no_norm_fingerprints(case, previous):
    _, packed, _, _ = case
    # Use exactly representable weights and a fixed row ordering across CPU backends.
    for filename in (previous[1], previous[-1]):
        assets = torch.load(filename, weights_only=True)
        pred = assets["variants"]["previous"]
        for w in pred["weights"].values():
            w.fill_(0.125)
        if "ctx_temporal" in pred:
            pred["ctx_temporal"].fill_(0.5)
        torch.save(assets, filename)
    n = 132
    signs = (torch.arange(n)[:, None] + torch.arange(D)) % 2 * 2 - 1
    v = signs.expand(1, H, n, D).bfloat16().clone()
    v[:, :, :4] = 0
    kv = [(torch.zeros_like(v), v) for _ in range(L)]
    scores = {l: (torch.arange(n) * L * H + l * H + torch.arange(H)[:, None]).float() for l in range(L)}
    fingerprints = {
        ("archive", 1): "66259e07ef7bd15ea13cbb3487e5390afdbd6a1e1e092940bad9a4a4b03ea96e",
        ("param", 0): "32471c8e935e25bbb12d17dd64221dc560635c410cd825e86dfa17ab3fb6d912",
        ("param", 1): "6fbc6ee76273f88bef2746459a2bdc196357e0a44da44d83df1baa88dc165719",
    }
    for (model, side), digest in fingerprints.items():
        flags = [*ctx_flags(16, 1), "KVH_CTX_PASSES=3", f"KVH_CTX_MODEL={model}", f"KVH_SIDE={side}"]
        codec = packed("c30", previous, flags).KVCompressor(None, None)
        blob = compress(codec, kv, scores)["pack2"]
        assert hashlib.sha256(blob.numpy().tobytes()).hexdigest() == digest


def test_side_keeps_short_row_codes_and_head_gains(case):
    _, packed, (kv, scores, _), _ = case
    kv = [(k[:, :, :13], v[:, :, :13]) for k, v in kv]
    scores = {l: s[:, :13] for l, s in scores.items()}
    flags = ["KVH_KEEP=0.16", "KVH_TAIL=1", "KVH_NORM_K=row", "KVH_NORM_V=head"]
    plain = packed("plain", [], flags).KVCompressor(None, None)
    ref = compress(plain, kv, scores)
    side = packed("side", [], [*flags, "KVH_SIDE=1"]).KVCompressor(None, None)
    archive = compress(side, kv, scores)
    codes, gains = archive["norm"]
    assert codes.numel() == 3 and codes.dtype == torch.int8 and gains.dtype == torch.float16
    assert torch.equal(codes, ref["norm"][0]) and torch.equal(gains, ref["norm"][1])
    check_cache(plain.decompress(ref), side.decompress(archive))
