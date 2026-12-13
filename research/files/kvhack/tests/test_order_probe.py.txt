"""CPU checks for the per-request decode-order probe."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solutions import order_probe as op  # noqa: E402
from tools import dpcm_probe as probe  # noqa: E402


@pytest.fixture(scope="module")
def case():
    """Three calibration segments and one held-out segment from the same generator."""
    made = [op.synthetic(seed, length=24) for seed in (3, 4, 5, 6)]
    var = made[0][1]
    preds, sizes = {}, {}
    for order in op.ORDERS:
        preds[order], sizes[order] = probe.fit_joint([seg for seg, _ in made[:3]], var, order, False)
    return made[3][0], var, preds, sizes


def with_v(segment, factor):
    layers = [[probe.Head(row.pos, torch.stack([row.y[0], row.y[1] * factor])) for row in layer]
              for layer in segment.layers]
    return probe.Segment(segment.length, layers)


def test_uniform_orders_reproduce_measure_joint(case):
    seg, var, preds, _ = case
    layers = len(seg.layers)
    for order in op.ORDERS:
        mine = op.measure(seg, var, preds[order], [order] * layers)
        theirs = probe.measure_joint(seg, var, {"joint": preds[order]})["methods"]["joint"]
        assert mine["whole"]["bits"] == [theirs["K"]["bits"], theirs["V"]["bits"]]
        assert mine["whole"]["mse"] == [theirs["K"]["mse"], theirs["V"]["mse"]]
        assert mine["whole"]["scalars"] == theirs["K"]["scalars"] + theirs["V"]["scalars"]


def test_a_kind_is_a_source_only_after_it_is_decoded(case):
    seg, var, preds, _ = case
    layers = len(seg.layers)
    changed = with_v(seg, 7.0)
    for order, expect_k_equal in (("KV", True), ("VK", False)):
        _, a = op.reconstruct(seg, var, preds[order], [order] * layers)
        _, b = op.reconstruct(changed, var, preds[order], [order] * layers)
        k_keys = [key for key in a if key[1] == 0]
        assert all(torch.equal(a[key], b[key]) == expect_k_equal for key in k_keys)
    # V is the second kind under VK, so its own coefficients do change with its input.
    _, a = op.reconstruct(seg, var, preds["VK"], ["VK"] * layers)
    _, b = op.reconstruct(changed, var, preds["VK"], ["VK"] * layers)
    assert any(not torch.equal(a[key], b[key]) for key in a if key[1] == 1)


def test_selection_metadata_and_fresh_decode(case):
    seg, var, preds, sizes = case
    report = op.probe_segments([seg], var, preds, sizes)
    row = report["segments"][0]
    orders, layers, heads = row["layer"]["orders"], row["layers"], row["heads"]
    assert orders != [op.ORDERS[0]] * layers, "the fixture must exercise a changed order"
    assert row["layer"]["total"]["bits"] != row["fixed"]["VK"]["total"]["bits"]
    choice = {l: orders[l] for l in range(layers)}
    pred = op.merge(preds, choice)
    anchor = probe.pred_digest(pred)
    meta = op.pack_orders(orders, preds["VK"]["previous"], layers, heads, anchor)
    assert meta is not None and len(meta) == row["layer"]["meta_bytes"]
    fresh = op.unpack_orders(meta, layers, heads, anchor)
    assert fresh == orders
    symbols, decoded = op.reconstruct(seg, var, pred, orders)
    pos = {key: seg.layers[key[0]][key[2]].pos for key in symbols}
    again = op.decode(symbols, pos, var, pred, fresh, seg.length, heads)
    assert sorted(again) == sorted(decoded)
    assert all(torch.equal(again[key], decoded[key]) for key in decoded)
    with pytest.raises(ValueError):
        op.unpack_orders(meta, layers, heads, "not these assets")
    with pytest.raises(ValueError):
        op.unpack_orders(meta[:-1] + bytes([meta[-1] ^ 1]), layers, heads, anchor)
    assert op.pack_orders([op.ORDERS[0]] * layers, False, layers, heads, anchor) is None
    assert op.unpack_orders(None, layers, heads, anchor) == [op.ORDERS[0]] * layers


def test_metadata_layout_bytes():
    anchor = "assets"
    assert op.pack_orders(["KV"] * 4, True, 4, 2, anchor) is not None
    assert len(op.pack_orders(["KV"] * 4, True, 4, 2, anchor)) == 4 + 1 + op.DIGEST
    head = op.pack_orders([["KV", "VK"]] * 4, False, 4, 2, anchor)
    assert len(head) == 4 + 1 + op.DIGEST
    assert op.unpack_orders(head, 4, 2, anchor) == [["KV", "VK"]] * 4
    assert op.pack_orders(["VK"] * 4, False, 4, 2, anchor) is None
    with pytest.raises(ValueError):
        op.pack_orders(["VK", "KV"], False, 4, 2, anchor)


def test_decision_rule_is_paired_and_includes_metadata(case):
    seg, var, preds, sizes = case
    report = op.probe_segments([seg], var, preds, sizes)
    pooled = report["pooled"]["layer"]
    for order in op.ORDERS:
        bits = sum(pooled["bits"]) + pooled["meta_bits"]
        assert pooled["saving"][order] == pytest.approx(1 - bits / pooled["fixed_bits"][order])
    strict = op.probe_segments([seg], var, preds, sizes, min_saving=1.0)
    assert strict["pooled"]["layer"]["qualifies"] is False
    assert strict["pooled"]["layer"]["reason"].startswith("kill:")


def test_missing_source_rows_are_zero_with_a_zero_presence_bit():
    cols = {(0, 1, 0): torch.tensor([1])}
    pred = dict(order="VK", previous=False, cols=cols, weights={})
    state = op.LayerOrderState(10, pred, ["VK", "KV"])
    state.remember((0, 1, 0), torch.tensor([5, 7]), torch.tensor([[0.0, 2.0], [0.0, 3.0]]))
    x = state.features((0, 0, 0), torch.tensor([5, 6, 7]))
    assert x.shape == (3, 3), "one source column, its presence bit, and the final constant"
    assert x[:, 0].tolist() == [2.0, 0.0, 3.0]
    assert x[:, 1].tolist() == [1.0, 0.0, 1.0]
    assert x[:, 2].tolist() == [1.0, 1.0, 1.0]
    # K is decoded first under KV, so this K head has no V source at all in that layer.
    kv = op.LayerOrderState(10, dict(pred, order="KV"), ["KV", "KV"])
    kv.remember((0, 1, 0), torch.tensor([5, 7]), torch.tensor([[0.0, 2.0], [0.0, 3.0]]))
    assert kv.features((0, 0, 0), torch.tensor([5, 6, 7])) is None
