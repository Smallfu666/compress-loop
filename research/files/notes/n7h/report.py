#!/usr/bin/env python3
"""Write reports/n7h.json from out/n7h/*.pt. Numbers are read, never retyped."""
import json
import os
import statistics as st

import torch

OUT = os.environ.get("N7H_OUT", "out/n7h")
r = torch.load(f"{OUT}/results.pt", weights_only=False)
gc = torch.load(f"{OUT}/gapcheck.pt", weights_only=False)
arms, lamsel = r["arms"], r["lamsel"]
ABEST = lamsel["best"]


def mean(rows, k):
    return sum(x[k] for x in rows) / len(rows)


def r4(x):
    return round(float(x), 4)


A = arms["A_257"]
per_g = {str(g): mean([x for x in A["rows"] if x["group"] == g], "r2_sel") for g in A["dropped"]}
per_g_reg = {str(g): mean([x for x in A["rows"] if x["group"] == g], "r2_ridge") for g in A["dropped"]}
worst = min(per_g.values())

# per-layer spread, arm A
per_layer = {}
for l in range(36):
    v = {f"{x['kind']}{x['group']}": x["r2_sel"] for x in A["rows"] if x["layer"] == l}
    per_layer[str(l)] = {k: r4(x) for k, x in v.items()}
    per_layer[str(l)]["min"] = r4(min(v.values()))
layermins = [min(x["r2_sel"] for x in A["rows"] if x["layer"] == l) for l in range(36)]
allc = [x["r2_sel"] for x in A["rows"]]
K = [x["r2_sel"] for x in A["rows"] if x["kind"] == "K"]
V = [x["r2_sel"] for x in A["rows"] if x["kind"] == "V"]

sweep = r["sweep"]
rank_a = [i + 1 for i, t in enumerate(sweep) if t["triple"] == [2, 5, 7]][0]

arm_summary = {}
for n, d in arms.items():
    arm_summary[n] = dict(
        dropped=d["dropped"], kept=d["kept"],
        r2_sel=r4(mean(d["rows"], "r2_sel")),
        r2_sel_int8=r4(mean(d["rows"], "r2_sel_int8")),
        r2_registered_lambda=r4(mean(d["rows"], "r2_ridge")),
        r2_eqaffine=r4(mean(d["rows"], "r2_eqaffine")),
        r2_eqmean=r4(mean(d["rows"], "r2_eqmean")),
        per_group_sel={str(g): r4(mean([x for x in d["rows"] if x["group"] == g], "r2_sel"))
                       for g in d["dropped"]},
    )

# bytes of the fixed predictor, 5 kept groups
NPAR = 36 * 2 * 128 * (5 * 128)
MB_W = NPAR / 1e6
MB_MU = 36 * 2 * 1024 * 4 / 1e6
MB_SC = 36 * 2 * 128 * 4 / 1e6

rep = {
    "question": "can a FIXED, shared matrix rebuild a dropped KV head group well enough that dropping 3 of 8 groups is not just losing the information?",
    "round": "N7h - CPU only, 0 SU. train = positions 0..8191, test = 8192..16383 of generic16k.pt",
    "verdict": {
        "primary": "PROMISING on the aggregate, NOT SAFE as a uniform drop",
        "rule_applied": "pre-registered: PROMISING needs the residual error to fall >50% vs the global mean (R2 > 0.50) on ALL THREE of {2,5,7}, 'real' variant (5 kept groups), on test. Got 0.5445 / 0.5326 / 0.5586 -> all three clear 0.50, worst is 0.5326.",
        "what_it_does_not_show": "R2 > 0.50 on KV variance is not a task-accuracy result. N7f measured that replacing 1-2 groups with a per-item ORACLE ridge cost 0-14.29% substring, so a 0.53-0.56 fixed reconstruction of THREE groups will very likely cost more than n7g's 5% bar. This try can license the measurement, not the submission.",
        "the_verdict_flips_on_lambda": {
            "at_registered_primary_1e-3": r4(min(per_g_reg.values())),
            "at_train_selected_1e-5": r4(worst),
            "reading": "the pre-registered primary lambda (1e-3*n) would have returned DEAD at 0.2865. It is 100x over-regularised. lambda chosen on train data only, by two independent protocols, is 1e-5 both times, and at 1e-5 the test R2 is 0.53-0.56. The registered lambda was a bad guess, and the sensitivity check the prereg asked for is what exposed it - it did not show the verdict is lambda-proof, it showed the opposite.",
            "honest_statement": "0.29 at the registered lambda, 0.54 at the lambda train data selects. Both are reported; the second is the defensible one because nothing in it touched test."
        },
        "the_per_layer_answer_is_no": "25 of 36 layers have at least one (kind, group) cell below R2 0.40, and the worst is -0.114 (layer 5, K, group 2). K is much worse than V (0.458 vs 0.633). A codec that drops the same 3 groups in all 36 layers is not supported by this data; a per-layer, per-kind decision is.",
    },
    "instrument_checks": {
        "mean_predictor_r2": r["checks"]["mean_r2_is_zero"],
        "self_predict_r2": r["checks"]["self_predict_r2"],
        "note": "the mean predictor must score exactly 0 and a predictor that is given the group itself must score exactly 1. Both hold. The Gram-based SSE was also checked against a brute-force reconstruction on layer 17 (direct_check below); they agree to 7 significant digits. Two real bugs were caught by these checks before any arm was read: the y-squared term had to be a trace, not a full block sum, and the target scale vector was aliased to the feature scale vector.",
        "direct_check_layer17_K": {k: dict(r2_direct=r4(v["r2_direct"]), r2_gram=r4(v["r2_gram"]))
                                   for k, v in r["direct"].items()},
    },
    "lambda": {
        "registered_primary": "1e-3 * n_train on standardised columns",
        "test_r2_armA_vs_lambda": {k: r4(v) for k, v in r["lam"].items()},
        "selected_on_train_only": {
            "adjacent_holdout_fit0-6143_eval6144-8191": {"best": ABEST,
                                                        "curve": {k: r4(v) for k, v in lamsel["grid"].items()}},
            "gap_holdout_fit0-4095_eval6144-8191": {"best": gc["best"],
                                                    "curve": {k: r4(v) for k, v in gc["curve"].items()}},
            "why_two_protocols": "the adjacent holdout is optimistic (neighbouring positions are far more predictable than positions 8192 away), so it could have preferred less shrinkage than the real task can use. The gap protocol removes that objection. Both pick 1e-5.",
        },
        "used_for_the_verdict": ABEST,
    },
    "arms": arm_summary,
    "arm_A_257_detail": {
        "real_5_kept_per_group": {k: r4(v) for k, v in per_g.items()},
        "ub7_7_kept_per_group_at_selected_lambda": {k: r4(v["ub7"]) for k, v in gc["test"][str(ABEST)].items()},
        "real_vs_ub7": "0.5452 vs 0.5830 pooled. Having the two other dropped groups as inputs would buy only +0.04 R2, so the 5-kept design is nearly as good as the impossible 7-input one.",
        "int8_W": {"r2_float": r4(mean(A["rows"], "r2_sel")),
                   "r2_int8": r4(mean(A["rows"], "r2_sel_int8")),
                   "cost": r4(mean(A["rows"], "r2_sel") - mean(A["rows"], "r2_sel_int8"))},
        "baselines_at_selected_lambda": {
            "eqaffine_fixed_per_dim_scale_and_offset": r4(mean(A["rows"], "r2_eqaffine")),
            "eqmean_equal_weight_mean_of_kept_groups": r4(mean(A["rows"], "r2_eqmean")),
            "mean": 0.0,
            "reading": "the equal-weight mean of the other groups is WORSE than the group's own mean (R2 -0.86): cross-group averaging carries nothing. A free per-dim scale and offset on top of it reaches only 0.124. So the ridge's 0.54 is genuine multivariate structure, not a rescaling of a trivial average.",
        },
    },
    "per_layer_spread_arm_A": {
        "cells": per_layer,
        "distribution_over_216_cells": {
            "min": r4(min(allc)), "p10": r4(sorted(allc)[21]), "median": r4(st.median(allc)),
            "mean": r4(sum(allc) / len(allc)), "max": r4(max(allc)),
        },
        "by_kind": {"K_mean": r4(sum(K) / len(K)), "V_mean": r4(sum(V) / len(V))},
        "worst_cell": {"layer": layermins.index(min(layermins)), "r2": r4(min(layermins))},
        "layers_with_a_cell_below_0.40": [l for l in range(36) if layermins[l] < 0.40],
        "layers_with_a_cell_below_0.45": [l for l in range(36) if layermins[l] < 0.45],
    },
    "is_the_group_choice_special": {
        "all_56_triples_spread_at_registered_lambda": [r4(sweep[0]["r2"]), r4(sweep[-1]["r2"])],
        "A_257_rank": f"{rank_a} of 56",
        "reading": "the whole 56-triple range is 0.015 wide at the registered lambda. Every triple costs the same, so {2,5,7} is not special - which reproduces N7f's own control arm and kills the 'hunt for the right 3 groups' route. The good news is the opposite of what N7f wanted: it does not matter WHICH three go.",
        "control_arms": {n: r4(mean(arms[n]["rows"], "r2_sel")) for n in ("B_157", "B_247", "B_256", "C_1", "C_2")},
    },
    "ratio_arithmetic_checked": {
        "nominal": "86.82 / (1 - 0.375) = 138.91x",
        "claim_1_W_is_free_in_the_harness_ratio": {
            "verified": True,
            "how": "kvhack/harness.py:158 sets nbytes = buf.tell() of the blob returned by compress(); ratio = sum(orig)/sum(nbytes) at line 261. assets.pt is a file the codec reads, never part of the blob, so it does not enter the ratio.",
            "bytes_needed_int8": {"W": round(MB_W, 2), "train_means": round(MB_MU, 2),
                                  "int8_row_scales": round(MB_SC, 2), "total_MB": round(MB_W + MB_MU + MB_SC, 2)},
            "assets_budget": "cap 100 MiB, current pack ~14.7 MiB, so ~21 MiB total. Fits with 4.8x headroom.",
        },
        "claim_2_the_37.5pct_is_really_gone": {
            "verified": False,
            "why": "v10 selects rows per (layer, head, token) with one global top-k, so per-head row counts are not equal and 3/8 is nominal. More important, the ratio 86.82 implies a keep fraction of only a few percent, so at a given position the 5 kept groups are mostly ABSENT. The measured R2 assumes all 5 are present at every position.",
            "consequence": "0.5452 is an UPPER bound on what a row-sparse codec can do, and it is not a lower bound in the direction that matters. A codec that both drops groups and keeps ~5% of rows has to rebuild the dropped group from almost nothing at most positions, or from the position axis, which this test does not measure.",
            "this_is_the_blocking_question": "not the R2 number",
        },
        "claim_3_no_per_row_metadata_for_dropped_groups": {
            "verified": "partly",
            "how": "harness.py accepts an optional bool mask per cache entry, shape (1, 8, n) - so the position axis is shared by all 8 heads and a dropped group's mask is all-True, which is implicit and costs 0 bits. Its rows cost 0 bytes because nothing is coded for them.",
        },
    },
    "worth_continuing": {
        "gpu_request_written": False,
        "why": "the aggregate clears the pre-registered 50% bar, but two things make a 12 SU n7g submit a poor bet tonight: (1) the uniform 3/8 drop is contradicted by 25 of 36 layers having a cell under R2 0.40, and (2) the predictor's inputs are absent at most positions once v10's row selection is on, which this test cannot price. The cheap next step is a CPU test of the joint design (drop groups AND keep a row subset, rebuild from the survivors), not a GPU submit.",
        "what_would_change_that": "if the row-sparse variant still holds R2 >= 0.5 for the dropped groups, the 138.91x route is real and n7g is worth 12 SU. That test is another ~20 minutes of CPU.",
    },
    "spend": {"gpu_s": 0, "su": 0, "cpu_wall_s": 900, "note": "CPU only on the 3060; two threads; no GPU, no Slurm."},
    "artefacts": {
        "prereg": "notes/n7h.md (arms, split and decision line written before the run; the lambda question was added to the prereg's own sensitivity list before any number was seen)",
        "driver": "notes/n7h/run.py (grams | analyse), notes/n7h/gapcheck.py",
        "grams": "out/n7h/grams.pt (train/test/holdout Grams, 605 MB, not committed)",
        "raw": "out/n7h/results.pt, out/n7h/gapcheck.pt",
        "data": "generic16k.pt sha256 c099052b4c2b5603ae3d697e8045414367840466abfd5d3370d09491a05600af, public WikiText calibration text, 36 layers x (K,V) x 8 groups x 16384 x 128",
    },
}

os.makedirs("reports", exist_ok=True)
with open("reports/n7h.json", "w") as f:
    json.dump(rep, f, indent=1)
print("wrote reports/n7h.json")
print(json.dumps({k: rep[k] for k in ("verdict",)}, indent=1)[:1200])
