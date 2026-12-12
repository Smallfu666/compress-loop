"""CPU checks for P07 (kvhack/notes/p07_mask_teacher.py). Tiny random Qwen3, synthetic tokens."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p06_kl_eval as p  # noqa: E402
import p07_mask_teacher as q  # noqa: E402

KW = dict(keep=0.4, tail=8, length=6, count=15)


@pytest.fixture(scope="module")
def setup():
    model = p.build_tiny(7, layers=2, kv_heads=2, group=2, dim=16, vocab=64)
    ids = p.synthetic_context(64, 160, 7)
    return model, ids, q.evaluate(model, ids, **KW)


def test_first_prediction_is_shared_by_all_segments(setup):
    model, ids, res = setup
    rows = p.replay(model, res["kv"], res["mask"], res["seg"], res["n"], p.prompt_ids(model))
    assert torch.equal(rows[:, 0], rows[:1, 0].expand_as(rows[:, 0]))
    assert not torch.equal(rows[:, 1], rows[:1, 1].expand_as(rows[:, 1]))


def test_same_teacher_zero_and_checks(setup):
    model, _, res = setup
    chk = q.checks(model, res)
    assert chk["same_teacher"] == 0 and chk["full_uncompressed"] < 1e-9
    assert chk["step1.0"] < chk["step4.0"] and chk["v0_zeroed"] > chk["step1.0"]


def test_budget_and_held_never_decides(setup):
    model, ids, res = setup
    assert all(abs(r["bits"] / res["budget"] - 1) < 5e-3 for r in res["report"].values())
    noise = torch.randint(0, 60, res["seg"].shape, generator=torch.Generator().manual_seed(1))
    moved = q.evaluate(model, ids, held_seg=noise, **KW)
    assert moved["new"] == res["new"] and moved["old"] == res["old"]
    for name, r in res["report"].items():
        for key in ("mask", "full"):
            assert (r[key]["fit"], r[key]["gate"]) == (moved["report"][name][key]["fit"],
                                                       moved["report"][name][key]["gate"])
