import hashlib

import pytest
import torch

from test_v10_pack2 import check_cache
from test_v10_pred import D, H, L, case, compress, fit_pred, standalone_roundtrip, v10


@pytest.fixture
def full(case, tmp_path):
    paths, packed, sample, _ = case
    weights = tmp_path / "weights.pt"
    fit_pred.main([*paths, "--layers", "previous", "--ctx-temporal", "linear", "--out", str(weights)])
    bundle = torch.load(weights, weights_only=True)
    pred = bundle["variants"]["previous"]
    for weight in pred["weights"].values():
        weight.zero_()
        weight[0] = 1
        weight[-1] = 0.25
    pred["ctx_temporal"].fill_(0.5)
    torch.save(bundle, weights)

    def arm(name, *extra):
        flags = ["KVH_KEEP=0.16", "KVH_NORM_K=row", "KVH_PRED=ctx", "KVH_CTX_BUCKETS=16",
                 "KVH_CTX_PASSES=3", "KVH_PACK2=1", "KVH_SIDE=1", *extra]
        return packed(name, ["--pred", str(weights), "--pred-previous-layer"], flags)

    return arm, sample[:2]


def test_control_fingerprint(full):
    arm, _ = full
    count = 132
    signs = (torch.arange(count)[:, None] + torch.arange(D)) % 2 * 2 - 1
    values = signs.expand(1, H, count, D).bfloat16().clone()
    values[:, :, :4] = 0
    kv = [(torch.zeros_like(values), values) for _ in range(L)]
    scores = {layer: (torch.arange(count) * L * H + layer * H + torch.arange(H)[:, None]).float()
              for layer in range(L)}
    for module in (arm("default"), arm("zero", "KVH_VSHRINK=0")):
        blob = compress(module.KVCompressor(None, None), kv, scores)["pack2"]
        digest = hashlib.sha256(blob.numpy().tobytes()).hexdigest()
        assert digest == "43bc48b664e16ceab95e013b0ec1010ec1766ca878b572c373d053156cfa35b8"


def test_conditional_price_and_margin():
    scaled = torch.tensor([[0.55, -0.55, 0.55, 0.55, 0.78, 1.55, -1.55, 0.0, 0.5625]])
    symbols = scaled.round().short()
    groups = torch.tensor([[0, 0, 1, 2, 0, 3, 3, 0, 4]], dtype=torch.int16)
    counts = torch.zeros(v10.CTX_GROUPS, v10.CTX_SYMBOLS, dtype=torch.long)
    center = v10.CTX_ALPHA
    counts[0, center] = 1000
    counts[1, center + 1] = 1000
    counts[2, center:center + 2] = torch.tensor([150, 100])
    counts[3, [center - 1, center + 1]] = 1000
    counts[4, center - 1:center + 1] = torch.tensor([1, 2])
    live = torch.ones_like(symbols, dtype=torch.bool)
    result = v10._vshrink_symbols(symbols, scaled, torch.tensor([2.]), torch.tensor([True]),
                                  live, groups, counts, 2.)
    assert result.tolist() == [[0, 0, 1, 1, 1, 1, -1, 0, 1]]


def test_protect_top_quarter_including_ties_and_tail():
    scores = torch.tensor([[[10., 9., 9., 8., 1.], [20., 7., 6., 5., 0.]]])
    mask = torch.ones_like(scores, dtype=torch.bool)
    mask[0, 1, 0] = False
    assert v10._vshrink_rows(scores, mask, 1).tolist() == [
        [[False, False, False, True, False], [False, True, True, True, False]]]
    assert not v10._vshrink_rows(scores, mask, 5).any()


def capture_encoder(encoder, kv, scores, monkeypatch):
    captured = {}
    ctx_rows = encoder._ctx_rows

    def capture(state, layer, kind, rec, live, shrink, *, symbols):
        coeff, groups = ctx_rows(state, layer, kind, rec, live, shrink, symbols=symbols)
        if kind == 1:
            captured[layer, kind] = rec, live, symbols.clone(), coeff.clone()
        else:
            captured[layer, kind] = symbols.clone()
        return coeff, groups

    with monkeypatch.context() as patch:
        patch.setattr(encoder, "_ctx_rows", capture)
        archive = compress(encoder, kv, scores)
    return archive, captured


@pytest.mark.parametrize("price", [7, 2])
def test_full_coder_reconstructs_encoder_rows(full, tmp_path, monkeypatch, price):
    arm, (kv, scores) = full
    control = arm("control").KVCompressor(None, None)
    original, reference = capture_encoder(control, kv, scores, monkeypatch)
    baseline = control.decompress(original)
    module = arm("shrink", f"KVH_VSHRINK={price}")
    encoder = module.KVCompressor(None, None)
    archive, captured = capture_encoder(encoder, kv, scores, monkeypatch)
    separate, decoded = standalone_roundtrip(tmp_path / "shrink", kv, scores)
    assert torch.equal(archive["pack2"], separate["pack2"])
    check_cache(decoded, control.decompress(archive))
    fields = module._unpack_side(module._unpack2_blob(archive["pack2"]))
    sink = fields["nsink"]
    body_scores = []
    for layer in range(len(kv)):
        rec = captured[layer, 1][0]
        body_scores.append(scores[layer][rec["head"], rec["rows"] + sink][rec["body"]])
    kept = torch.cat(body_scores).sort(descending=True).values
    protected = kept[(len(kept) - 1) // 4]
    changed = 0
    for layer, (keys, values, mask) in enumerate(baseline):
        assert torch.equal(reference[layer, 0], captured[layer, 0])
        rec, live, symbols, coeff = captured[layer, 1]
        heads, positions = rec["head"], rec["rows"] + sink
        before = reference[layer, 1][2]
        diff = before != symbols
        assert torch.equal(symbols[diff], (before - before.sign())[diff])
        assert not (diff & ~live).any()
        assert not diff[~rec["body"] | (scores[layer][heads, positions] >= protected)].any()
        changed += int(diff.sum())
        assert torch.equal(decoded[layer][0], keys)
        assert torch.equal(decoded[layer][2], mask)
        intended = encoder._raw_rows(coeff, rec, encoder._B[layer, 1], fields["mu"][layer, 1].float(),
                                     fields["s"][layer, 1].float(), None)
        expected = values.clone()
        for head, (start, middle, _) in enumerate(rec["spans"]):
            expected[0, head, sink:sink + middle - start] = intended[start:middle, 0].bfloat16()
        assert torch.equal(decoded[layer][1], expected)
    assert changed > 0


@pytest.mark.parametrize("price", ["-1", "nan", "inf", "bad"])
def test_reject_invalid_price(full, price):
    arm, _ = full
    with pytest.raises(SystemExit, match="KVH_VSHRINK"):
        arm("bad", f"KVH_VSHRINK={price}")


@pytest.mark.parametrize("extra", ["KVH_CTX_MODEL=param", "KVH_SHRINK=auto", "KVH_SHRINK=0.1"])
def test_reject_incompatible_pricing(full, extra):
    arm, _ = full
    with pytest.raises(SystemExit, match="KVH_VSHRINK"):
        arm("bad", "KVH_VSHRINK=2", extra)
