"""COV2 analysis (3060, CPU): what each coverage variant does to the per-position cell budget.

Reads S[36, 8, 4096], the KVzap score matrix of captured/generic4k.pt computed by out/cov2/dell, and calls
the *shipped* v16.KVCompressor._select for every variant, so the code measured here is the code delivered.
Writes reports/cov2.json and prints the slot table.
"""
import importlib.util
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SCORES = os.path.join(ROOT, "out", "cov2", "dell", "scores.npy")
ASSETS = os.environ.get("COV2_ASSETS") or os.path.expanduser(
    "~/compress-loop-worktrees/ds-r1a/kvhack/out/kvzap12/assets.pt")
OUT = os.path.join(ROOT, "reports", "cov2.json")
SINK, TAIL = 4, 128
KEEPS = (0.03, 0.05, 0.08, 0.12, 0.18)
WEIGHTS = ("sum", "max", "zsum", "zmax")


def load_v16():
    os.environ["KVH_ASSETS"] = ASSETS
    path = os.path.join(ROOT, "kvhack", "solutions", "v16.py")
    spec = importlib.util.spec_from_file_location("v16", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    q = np.percentile(x, [0, 1, 10, 50, 90, 99, 100])
    return {"min": float(q[0]), "p1": float(q[1]), "p10": float(q[2]), "median": float(q[3]),
            "p90": float(q[4]), "p99": float(q[5]), "max": float(q[6]), "mean": float(x.mean()),
            "sum": float(x.sum())}


def run(mod, S, keep, mode, ntail, weight="sum"):
    os.environ["KVH_SELMODE"] = mode
    os.environ["KVH_COVW"] = weight
    os.environ["KVH_KEEP"] = repr(keep)
    os.environ["KVH_TAIL"] = str(ntail)
    c = mod.KVCompressor(None, None)
    nbody = S.shape[2] - SINK
    mask = c._select(S, SINK, nbody, ntail)  # [L, H, nbody] bool, exactly what compress() lays out
    per_pos = mask.sum(0).sum(0).numpy() if mask.dim() == 3 else mask.sum(0).numpy()
    per_cell = mask.sum(2).numpy()
    total = int(mask.sum())
    return mask, per_pos, per_cell, total


def main():
    S = torch.from_numpy(np.load(SCORES))  # [36, 8, 4096]
    L, H, n = S.shape
    nbody = n - SINK
    mod = load_v16()
    out = {"issue": "cov2: what k, and should part of the budget stay global", "agent": "ds-COV2",
           "gpu_su_spent": 0, "geometry": {"layers": L, "heads": H, "n": n, "sink": SINK,
                                           "tail": TAIL, "nbody": nbody, "cells": L * H},
           "source": {"scores": "out/cov2/dell/scores.npy", "capture": "captured/generic4k.pt",
                      "ids": "recovered from layer-0 K, median rel err 2.2e-3",
                      "head": "nvidia/KVzap-linear-Qwen3-8B@bfb0a917",
                      "model": "Qwen3-8B@b968826d, bf16 prefill of 4096 tokens on dell (CPU, 47 s)"}}

    # ---------------------------------------------------------------- 1. the tail arithmetic
    # global mode keeps max(round(keep*288*nbody), 288*ntail): below keep = ntail/nbody the second term wins.
    out["tail_arithmetic"] = {
        "tail_slots": (L * H) * TAIL,
        "keep_where_tail_stops_forcing": TAIL / nbody,
        "note": "global keeps max(round(keep*288*nbody), 288*ntail) slots. Below keep = 128/4092 = .0313 the "
                "forced tail is the whole budget, so at keep .03 on a 4k context the global baseline keeps "
                "exactly the 128 tail tokens and zero body rows. coverage at k = 9 keeps 9 cells on every one "
                "of the 4092 body positions including the tail, i.e. its real change is that the tail is "
                "thinned from 288 cells to 9. Set KVH_TAIL=0 on both arms to compare allocation and nothing else.",
    }

    # ---------------------------------------------------------------- 2. the slot table
    table = {}
    for keep in KEEPS:
        k = max(1, int(round(keep * L * H)))
        budget = k * nbody
        rows = {}
        for label, mode, ntail, weight in (
                ("global_tail128", "global", TAIL, "sum"),
                ("global", "global", 0, "sum"),
                ("A_coverage_tail128", "coverage", TAIL, "sum"),
                ("A_coverage", "coverage", 0, "sum"),
                ("B_floor", "coverage_floor", 0, "sum"),
                ("C_tier_sum", "coverage_tier", 0, "sum"),
                ("C_tier_max", "coverage_tier", 0, "max"),
                ("C_tier_zsum", "coverage_tier", 0, "zsum"),
                ("C_tier_zmax", "coverage_tier", 0, "zmax"),
        ):
            mask, per_pos, per_cell, total = run(mod, S, keep, mode, ntail, weight)
            if label.startswith(("A", "B", "C")):
                # the invariant the whole comparison rests on: matched spend, no starved position
                assert total == k * nbody, (label, keep, total, k * nbody)
                assert int((per_pos == 0).sum()) == 0, (label, keep, int((per_pos == 0).sum()))
            rows[label] = {
                "cells_per_position": stats(per_pos),
                "rows_per_cell": stats(per_cell),
                "slots_total": total,
                "slots_vs_coverage_budget": total / budget,
                "positions_at_1_cell": int((per_pos == 1).sum()),
                "positions_starved": int((per_pos == 0).sum()),
                "positions_above_k": int((per_pos > k).sum()),
                "position_share_top1pct": float(np.sort(per_pos)[::-1][:max(1, nbody // 100)].sum() / total),
                "cell_share_top10pct": float(np.sort(per_cell.reshape(-1))[::-1][:max(1, L * H // 10)].sum() / total),
            }
            # overlap with the global selection at the same budget: how much of the global top set survives
            if label.startswith(("B", "C")):
                gm, _, _, _ = run(mod, S, keep, "global", 0)
                inter = int((mask & gm).sum())
                rows[label]["overlap_with_global"] = inter / total
            del mask
        table[f"keep_{keep:.2f}_k{k}"] = rows
    out["slot_table"] = table

    # ---------------------------------------------------------------- 3. the k sweep for A
    sweep = {}
    for keep in KEEPS:
        k = max(1, int(round(keep * L * H)))
        sweep[f"k{k}"] = {"keep": keep, "cells_per_position": k,
                          "budget_slots": k * nbody, "fraction_of_cells": k / (L * H),
                          "bytes_scale_vs_k9": k / 9}
    out["k_sweep"] = sweep

    # ---------------------------------------------------------------- 4. where the score mass is
    body = S[:, :, SINK:].numpy()
    per_pos_max = body.max(0)
    per_pos_sum = body.sum(0)
    z = (body - body.mean(2, keepdims=True)) / np.maximum(body.std(2, keepdims=True), 1e-6)
    top1 = body.reshape(L * H, nbody).argsort(0)[-1]
    out["score_shape"] = {
        "per_position_max": stats(per_pos_max),
        "per_position_sum": stats(per_pos_sum),
        "per_cell_mean": stats(body.mean(2)),
        "per_cell_std": stats(body.std(2)),
        "top_cell_position": stats(top1),
        "spearman_max_vs_zsum": float(np.corrcoef(
            np.argsort(np.argsort(per_pos_max)), np.argsort(np.argsort(z.sum(0))))[0, 1]),
        "note": "per_cell_mean spread is the reason KVH_COVW=sum needs care: a constant offset per cell adds a "
                "term every position shares, which zsum removes before summing.",
    }

    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({kk: {r: {"min": v["cells_per_position"]["min"], "median": v["cells_per_position"]["median"],
                               "max": v["cells_per_position"]["max"], "slots": v["slots_total"],
                               "at1": v["positions_at_1_cell"], "gtk": v["positions_above_k"],
                               "top1pct": round(v["position_share_top1pct"], 3),
                               "ovl": round(v.get("overlap_with_global", -1), 3)}
                          for r, v in rows.items()} for kk, rows in table.items()}, indent=0))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
