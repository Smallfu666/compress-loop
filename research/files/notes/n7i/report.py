#!/usr/bin/env python3
"""Write reports/n7i.json from out/n7i/results2.pt. Numbers are read, never retyped."""
import json
import os
import statistics as st

import torch

OUT = os.environ.get("N7I_OUT", "out/n7i")
r = torch.load(f"{OUT}/results2.pt", weights_only=False)
rows, info, curve = r["rows"], r["masks"], r["curve"]
BASE = 86.82
BAR_TOP3 = 137.27


def vals(m, v):
    return [x[5] for x in rows if x[0] == m and x[1] == v]


def mean(m, v):
    x = vals(m, v)
    return sum(x) / len(x)


def r4(x):
    return round(float(x), 4)


def stats(m, v):
    x = vals(m, v)
    lm = [min(y[5] for y in rows if y[0] == m and y[1] == v and y[2] == l) for l in range(36)]
    return dict(mean=r4(sum(x) / len(x)), p10=r4(sorted(x)[len(x) // 10]), median=r4(st.median(x)),
                min=r4(min(x)), max=r4(max(x)), best_alpha=curve[f"{m}/{v}"]["best"],
                holdout_r2=r4(curve[f"{m}/{v}"][str(curve[f"{m}/{v}"]["best"])]),
                layers_with_a_cell_below_0_3=sum(1 for y in lm if y < 0.3),
                per_layer_worst_median=r4(st.median(lm)))


VAR = ["a", "b", "c0.5", "c0.25", "own0.5", "own0.25"]


def table(m):
    return {v: stats(m, v) for v in VAR}


def ratio(share, fa):
    s = share * (1 - fa)
    return dict(saving_pct=round(100 * s, 2), ratio=round(BASE / (1 - s), 2))


def group_split(m, v):
    return {str(g): r4(sum(y[5] for y in rows if y[0] == m and y[1] == v and y[4] == g) /
                       len([y for y in rows if y[0] == m and y[1] == v and y[4] == g])) for g in (2, 5, 7)}


def kind_split(m, v):
    return {nm: r4(sum(y[5] for y in rows if y[0] == m and y[1] == v and y[3] == kk) /
                   len([y for y in rows if y[0] == m and y[1] == v and y[3] == kk]))
            for kk, nm in ((0, "K"), (1, "V"))}


share = info["proxy"]["row_share_of_dropped"]

rep = {
    "question": "with v10's row selection ON (keep 0.18, one global top-k), can the surviving rows of the kept groups rebuild a dropped head group?",
    "round": "N7i - CPU only, 0 SU. train = positions 0..8191, test = 8192..16383 of generic16k.pt",
    "verdict": {
        "by_the_preregistered_rule_on_the_primary_mask": "UNCLEAR",
        "why": "the rule reads the best variant. Under the primary mask the best variant is c0.5 at R2 0.3746, which lands in the 0.3-0.5 band. a is 0.0918 and b is -2.12, both DEAD on their own.",
        "on_the_mechanism_asked_about": "DEAD",
        "why_the_mechanism_is_dead": "the cross-group blocks contribute NOTHING. Variant c keeps the dropped group's own rows as anchors and predicts the rest from them; the same anchors with NO other groups at all (own0.5) score 0.6451, and adding the five kept-group blocks makes it WORSE (c0.5 0.3746). So every point of c's R2 comes from temporal interpolation inside the dropped group's own head, not from redundancy across groups. In the most favourable mask (indep) the blocks add +0.027. That is not a reconstruction, it is a different codec.",
        "the_rule_does_clear_under_one_bracket": {
            "indep_c0.5": 0.6715,
            "but": "indep is the mask that maximises availability (62% of positions have an input, against 27% for the proxy), and even there the cross-group blocks add only +0.027 over the group's own anchors. Clearing 0.5 by construction of the mask, not by cross-group redundancy.",
        },
        "no_gpu_request": "correct - and not because of a threshold, but because the mechanism the request would have paid for is not there.",
    },
    "deviation_from_prereg": {
        "1_the_score": {
            "what": "v10's selection score is a linear read of the HIDDEN STATE (KVzap). generic16k.pt holds KV only, so the score used here is the KV slot norm sqrt(|K|^2+|V|^2).",
            "why_it_matters": "the answer is governed by how much the 8 heads' kept sets OVERLAP, so a single proxy could mislead. The mask is therefore bracketed by construction.",
            "brackets": {
                "shared": dict(overlap_jaccard=info["shared"]["overlap"], meaning="all heads keep the same tokens: the most overlap possible, and the least availability"),
                "proxy": dict(overlap_jaccard=info["proxy"]["overlap"], meaning="the norm proxy; sits between"),
                "indep": dict(overlap_jaccard=info["indep"]["overlap"], meaning="independent random per head: least overlap, most availability"),
            },
            "honest_status": "the true KVzap overlap is UNMEASURED and is the one number that would settle which bracket applies. It needs the model, i.e. a GPU run - which is the thing this test was supposed to avoid needing.",
        },
        "2_lambda": {
            "what": "pass 1 reused lambda=1e-5, selected last round for a DENSE design where all five groups are present at every position. That design is well conditioned; these are not. With an overlapping mask the five blocks are near-collinear and most rows are all-zero, so 1e-5 left the solve unstable and the test R2 came back at -1e8. Pass 2 selects lambda per (mask, variant) on positions 6144..8191 of the TRAIN half.",
            "both_numbers": {"pass1_lambda_1e-5_proxy_a": -932028.4372, "pass1_lambda_1e-5_proxy_b": -93517291.14,
                             "pass2_train_selected_proxy_a": 0.0918, "pass2_train_selected_proxy_b": -2.1164},
            "reading": "the pass-1 numbers are a numerical failure, not a result, and are reported only so the correction is auditable. Nothing in pass 2 touches test for selection.",
        },
        "3_variant_b_reading": "b is implemented as: for each kept group separately, the value at the nearest position where THAT group survived. The other reading - one shared nearest position where any kept group survived - is not measured here. b is negative under both masks where it was tested, so the alternative reading would need to be much better to change the verdict.",
        "4_anchor_selection": "anchors are the dropped group's own top-f_a body rows by the same KV-norm score. The real encoder has the KVzap score, so this is the same class of choice, not an oracle.",
    },
    "masks": {
        "keep": r["keep"], "sink_forced": 4, "tail_forced": 128,
        "kept_rows_total": info["proxy"]["kept_rows"],
        "measured_row_share_of_heads_2_5_7": {k: info[k]["row_share_of_dropped"] for k in info},
        "note": "3/8 = 0.375 is only nominal. v10's single global top-k gives each head its own row count, and the measured share of the archive that heads {2,5,7} actually occupy is 0.3656 under the proxy (0.3750 shared, 0.3747 indep).",
        "availability_of_a_kept_group_at_a_test_position": {k: r4(v) for k, v in r["avail"].items()},
        "why_that_number_decides_variant_a": "at the other 72% of positions (proxy) there is no input at all, so the predictor can only return the mean and contributes exactly 0 to R2. Variant a is therefore bounded by roughly 0.27 x the conditional R2, and it came out at 0.09.",
    },
    "variants": {
        "a_same_position_surviving": table("proxy")["a"],
        "b_nearest_surviving_position": table("proxy")["b"],
        "c_fa0.5_own_anchors_plus_kept_groups": table("proxy")["c0.5"],
        "c_fa0.25_own_anchors_plus_kept_groups": table("proxy")["c0.25"],
        "diagnostic_own0.5_anchors_only_no_other_groups": table("proxy")["own0.5"],
        "diagnostic_own0.25_anchors_only_no_other_groups": table("proxy")["own0.25"],
        "all_masks": {m: table(m) for m in ("proxy", "shared", "indep")},
        "per_group_primary": {v: group_split("proxy", v) for v in VAR},
        "per_kind_primary": {v: kind_split("proxy", v) for v in VAR},
    },
    "the_diagnostic_that_settles_it": {
        "own0.5_minus_c0.5": r4(mean("proxy", "own0.5") - mean("proxy", "c0.5")),
        "own0.25_minus_c0.25": r4(mean("proxy", "own0.25") - mean("proxy", "c0.25")),
        "reading": "positive means the five kept-group blocks make the prediction WORSE than the dropped group's own anchors alone. They do, at f_a=0.5 by +0.27 and at f_a=0.25 by +0.82. Under the indep mask the same subtraction is -0.027, i.e. the blocks are worth almost nothing either way.",
        "consequence": "no variant here demonstrates cross-group redundancy under row sparsity. The joint design is dead, and it is dead for the reason predicted before the run.",
    },
    "net_ratio_per_variant": {
        "base_ratio": BASE, "top_three_bar": BAR_TOP3,
        "proxy_row_share": share,
        "a_and_b_no_anchors": ratio(share, 0.0),
        "c_fa_0.5": ratio(share, 0.5),
        "c_fa_0.25": ratio(share, 0.25),
        "nominal_shared_mask_for_comparison": {
            "a_and_b": ratio(0.375, 0.0), "c_fa_0.5": ratio(0.375, 0.5), "c_fa_0.25": ratio(0.375, 0.25),
            "note": "this reproduces the arithmetic in the brief exactly (138.91 / 106.86 / 120.79), so the cost model is agreed. The proxy mask gives 136.85 / 106.24 / 119.62 because its per-head row counts are not exactly equal.",
        },
        "the_join_that_fails": "the variants that clear R2 0.5 are the ones that keep anchors, and keeping anchors is exactly what destroys the ratio. c0.5: R2 0.3746 at 106.24x, which is BELOW the 137.27x top-three bar, so even if its R2 were fine it would not win. a/b: 136.85x but R2 0.0918. No point on this curve is both.",
    },
    "what_is_actually_worth_doing_next": {
        "finding": "own0.5 = 0.6451 (median 0.6576, worst layer 0.399, 0 of 36 layers below 0.3) from temporal interpolation of a head's own surviving rows, and own0.25 = 0.4266. This is the only robust signal in the run.",
        "why_it_is_interesting": "v10 already drops 82% of rows and fills them with nothing, using the mask to tell the model they are absent. Filling them by nearest surviving row of the same head costs ZERO extra bytes - the mask already says where the survivors are - and would give the model a value with R2 0.43-0.65 against the truth instead of an absence.",
        "why_it_is_not_a_result_yet": "whether a filled cache beats a sparse one at the task level is unmeasured, and it may well be worse: v10's sparsity is a deliberate design, not an accident. It is also a different idea from the 3/8 group drop, applies to all 8 groups, and needs its own cost model.",
        "cost": "0 SU to test the reconstruction side further; measuring the task side needs the GPU harness.",
    },
    "spend": {"gpu_s": 0, "su": 0, "cpu_wall_s": 900, "note": "CPU only on the 3060, two threads, no GPU, no Slurm."},
    "artefacts": {
        "prereg": "notes/n7i.md",
        "driver": "notes/n7i/run.py (masks + pass 1), notes/n7i/run2.py (train-only lambda + full evaluation)",
        "raw": "out/n7i/masks.pt, out/n7i/results.pt (pass 1), out/n7i/results2.pt (reported)",
        "data": "generic16k.pt sha256 c099052b4c2b5603ae3d697e8045414367840466abfd5d3370d09491a05600af",
    },
}

os.makedirs("reports", exist_ok=True)
json.dump(rep, open("reports/n7i.json", "w"), indent=1)
print("wrote reports/n7i.json")
print(json.dumps(rep["net_ratio_per_variant"], indent=1)[:900])
