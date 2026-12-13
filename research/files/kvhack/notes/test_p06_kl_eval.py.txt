"""CPU checks for the P06 KL evaluator (kvhack/notes/p06_kl_eval.py). Tiny random Qwen3, synthetic tokens."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p06_kl_eval as p  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    model = p.build_tiny(7, layers=2, kv_heads=2, group=2, dim=16, vocab=64)
    ids = p.synthetic_context(64, 160, 7)
    kv, scores = p.prefill(model, ids)
    mask = p.keep_mask(scores, 0.4, 8)
    seg = torch.stack([ids[0, s:s + 6] for s in p.segments(160, 6, 15)])
    return model, ids, kv, mask, seg


def test_decode_is_real_and_keeps_positions(setup):
    model, ids, kv, mask, _ = setup
    out = p.decode(model, p.encode(model, kv, mask, torch.full((2, 2, 2), 1e-4)))
    for l, ((k, v), (kd, vd)) in enumerate(zip(kv, out)):
        for h in range(2):
            kept = mask[l, h]
            # fp16 column mean and spread bound the error at a tiny step; K is re-rotated at its own positions.
            assert (kd[0, h, kept] - k[0, h, kept]).abs().max() < 2e-3
            assert (vd[0, h, kept] - v[0, h, kept]).abs().max() < 2e-3
            assert not kd[0, h, ~kept].any() and not vd[0, h, ~kept].any()


def test_uncompressed_kl_is_zero(setup):
    model, ids, kv, mask, seg = setup
    prompt = p.prompt_ids(model)
    teacher = p.replay(model, kv, None, seg, ids.shape[1], prompt)
    assert p.kl(teacher, p.replay(model, kv, torch.ones_like(mask), seg, ids.shape[1], prompt)).abs().max() < 1e-9


def test_no_position_sees_its_token_or_later(setup):
    model, ids, kv, mask, seg = setup
    prompt = p.prompt_ids(model)
    a = p.replay(model, kv, mask, seg, ids.shape[1], prompt)
    changed = seg.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % 60
    b = p.replay(model, kv, mask, changed, ids.shape[1], prompt)
    # Row i predicts token i: rows 0..3 read tokens < 3 only and must not move.
    assert torch.equal(a[:, :4], b[:, :4]) and not torch.equal(a[:, 4:], b[:, 4:])


def test_mask_equals_removing_the_rows(setup):
    model, ids, kv, _, seg = setup
    n = ids.shape[1]
    drop = torch.zeros(n, dtype=torch.bool)
    drop[10:60:3] = True
    mask = (~drop).expand(2, 2, n).clone()
    prompt = p.prompt_ids(model)
    masked = p.replay(model, kv, mask, seg, n, prompt)
    # Keys carry their original rotation, so a compact cache with new tokens at n, n+1, ... is the same attention.
    compact = [(k[:, :, ~drop], v[:, :, ~drop]) for k, v in kv]
    assert torch.allclose(masked, p.replay(model, compact, None, seg, n, prompt), atol=1e-5)


def test_kl_grows_with_step_and_damage(setup):
    model, ids, kv, mask, seg = setup
    prompt, n = p.prompt_ids(model), ids.shape[1]
    teacher = p.replay(model, kv, None, seg, n, prompt)
    score = lambda kv_s: float(p.kl(teacher, p.replay(model, kv_s, mask, seg, n, prompt)).mean())  # noqa: E731
    floor = score(kv)
    steps = [score(p.decode(model, p.encode(model, kv, mask, torch.full((2, 2, 2), f)))) for f in (0.1, 1.0, 4.0)]
    # A fine step sits at the eviction floor (it may land a hair below it by chance); coarser steps rise.
    assert abs(steps[0] - floor) < 0.01 * floor and steps[0] < steps[1] < steps[2]
    damaged = p.decode(model, p.encode(model, kv, mask, torch.ones(2, 2, 2)))
    damaged[1][1].zero_()
    assert score(damaged) > steps[1]


def test_budget_and_held_out_invariance(setup):
    model, ids, *_ = setup
    kwargs = dict(keep=0.4, tail=8, length=6, count=15)
    res = p.evaluate(model, ids, **kwargs)
    assert all(abs(r["bits"] / res["budget"] - 1) < 5e-3 for r in res["report"].values())
    noise = torch.randint(0, 60, res["seg"].shape, generator=torch.Generator().manual_seed(1))
    moved = p.evaluate(model, ids, held_seg=noise, **kwargs)
    assert (moved["pick"], moved["accept"]) == (res["pick"], res["accept"])
    for name, r in res["report"].items():
        assert (r["fit"], r["gate"]) == (moved["report"][name]["fit"], moved["report"][name]["gate"])
        assert r["held"] != moved["report"][name]["held"]
