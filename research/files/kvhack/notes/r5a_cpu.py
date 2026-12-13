"""r5a: a static per-(layer, head) keep table, solved offline by water-filling on KVzap's own coverage.

The shipped codec keeps ONE fraction of the (sink-excluded) body for the whole model and lets 288 (layer, head)
cells compete for it with a raw KVzap score, so the effective per-cell budget already varies.  This probe asks what
a *fixed* per-cell table would look like if the budget were solved to equalise each cell's mass coverage, at the
same total, and what it costs in the one statistic water-filling optimises.

Inputs: ds-r1a's out/attn_kvzap_16k.pt ({kvzap, mass} [36, 8, 16252], body already excludes sink 4 / tail 128).
No eval data, no model.

Allocations compared at the SAME total budget (mean f over 288 cells = the control's own body-competition fraction):
  uniform   every cell keeps f0 -- the brief's picture of the current codec, not the codec;
  control   the codec's actual rule: one global top-K on the raw KVzap score, tail forced;
  maxmin    water-filling: equalise coverage across cells (the axis);
  greedy    allocate the same budget by marginal coverage (sum-maximising, the other way to use the same signal).

Usage (repo root): .venv/bin/python kvhack/notes/r5a_cpu.py --attn ../../ds-r1a/kvhack/out/attn_kvzap_16k.pt \
    --out kvhack/out/r5a_alloc.json
"""
import argparse
import json

import torch

SINK, TAIL = 4, 128
KEEP = 0.12  # the codec's KVH_KEEP; the control keeps round(KEEP * 288 * (n - sink)) slots, tail included
GRID = [i / 400 for i in range(2, 401)]  # candidate keep fractions .005 .. 1.0, step .0025


def curve(s, a, grid=GRID):
    """coverage[i] = share of cell mass a captured by that cell's own top (grid[i] * n) KVzap slots."""
    order = s.argsort(descending=True)
    csum = (a[order].cumsum(0) / a.sum().double()).double()
    n = s.numel()
    idx = torch.clamp(torch.tensor([max(1, int(round(f * n))) - 1 for f in grid]), 0, n - 1)
    return csum[idx].tolist()


def cov_at(s, a, f):
    n = s.numel()
    return float(a[s.topk(max(1, int(round(f * n)))).indices].sum() / a.sum().double())


def keep_for(cov, C):
    for f, c in zip(GRID, cov):
        if c >= C:
            return f
    return 1.0


def stats(x):
    x = sorted(x)
    n = len(x)
    q = lambda p: x[min(int(p * n), n - 1)]
    return dict(min=round(x[0], 4), p10=round(q(0.1), 4), median=round(q(0.5), 4), p90=round(q(0.9), 4),
                max=round(x[-1], 4), mean=round(sum(x) / n, 4))


def spearman(a, b):
    ra, rb = torch.tensor(a).argsort().argsort().double(), torch.tensor(b).argsort().argsort().double()
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum() / (ra.pow(2).sum().sqrt() * rb.pow(2).sum().sqrt()).clamp_min(1e-30))


def maxmin(covs, budget, cap=0.60):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sum(min(keep_for(c, mid), cap) for c in covs) / len(covs) <= budget:
            lo = mid
        else:
            hi = mid
    return lo, [min(keep_for(c, lo), cap) for c in covs]


def greedy(covs, budget, floor=0.01):
    """Discrete marginal allocation: hand the next grid step to the cell that buys the most coverage."""
    idx = [min(range(len(GRID)), key=lambda i: abs(GRID[i] - floor)) for _ in covs]
    spent = sum(GRID[i] for i in idx) / len(covs)
    while True:
        best, bi = -1.0, -1
        for c, i in enumerate(idx):
            if i + 1 < len(GRID) and GRID[i + 1] <= 0.60:
                gain = covs[c][i + 1] - covs[c][i]
                if gain > best:
                    best, bi = gain, c
        if bi < 0:
            break
        step = GRID[idx[bi] + 1] - GRID[idx[bi]]
        if spent + step / len(covs) > budget + 1e-12:
            break
        idx[bi] += 1
        spent += step / len(covs)
    return [GRID[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attn", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = torch.load(a.attn, map_location="cpu", weights_only=False)
    sf, mf = d["kvzap"].double(), d["mass"].double()
    L, H, nfull = sf.shape
    assert (L, H) == (36, 8) and nfull == 16384, (sf.shape, d.get("meta"))
    # the codec's body is everything after the sinks; its last 128 rows are the forced tail, so the rows that
    # actually compete for the budget are [SINK : n - TAIL] -- the slice every earlier probe used.
    s, m = sf[:, :, SINK:nfull - TAIL].contiguous(), mf[:, :, SINK:nfull - TAIL].contiguous()
    n = s.shape[2]
    assert n == 16252, n
    nbody = n
    cells = [(l, h) for l in range(L) for h in range(H)]
    covs = [curve(s[l, h], m[l, h]) for l, h in cells]

    # the control's body-competition fraction: the codec keeps round(KEEP * 288 * (nbody + TAIL)) slots of which
    # 288 * TAIL are forced tail, so the free competition is over this fraction of the proxy body.
    f0 = (KEEP * (nbody + TAIL) - TAIL) / nbody
    total = int(round(f0 * len(cells) * nbody))  # free-competition slots at the control's budget

    res = {"attn": a.attn, "attn_sha_hint": d.get("meta", {}).get("note"), "shape": [L, H, n],
           "body": nbody, "keep_env": KEEP, "control_body_frac": round(f0, 6),
           "control_body_slots": total, "grid_step": GRID[1] - GRID[0]}

    # ---- 1. per-cell uniform f0 (the brief's picture of the current codec)
    uni = [cov_at(s[l, h], m[l, h], f0) for l, h in cells]
    res["uniform_per_cell"] = dict(f=[round(f0, 5)] * 288, coverage=stats(uni), total_coverage=round(sum(uni), 3))

    # ---- 2. the codec's real rule: one global top-K on the raw score over the free-competition body
    flat = s.reshape(-1)
    keepmask = torch.zeros((L, H, n), dtype=torch.bool)
    keepmask.reshape(-1)[flat.argsort(descending=True)[:total]] = True
    eff = [float(keepmask[l, h].sum()) / n for l, h in cells]
    ccov = [float(m[l, h][keepmask[l, h]].sum() / m[l, h].sum()) for l, h in cells]
    res["control_global_topk"] = dict(effective_keep=stats(eff), coverage=stats(ccov),
                                      total_coverage=round(sum(ccov), 3),
                                      starved_under_half_fair=sum(1 for x in eff if x < f0 / 2))

    # ---- 3. water-filling (the axis): equalise coverage at the same mean keep
    C, fmm = maxmin(covs, f0)
    mm_cov = [cov_at(s[l, h], m[l, h], fmm[i]) for i, (l, h) in enumerate(cells)]
    res["maxmin_waterfill"] = dict(floor_coverage=round(C, 4), f=stats(fmm), coverage=stats(mm_cov),
                                   total_coverage=round(sum(mm_cov), 3), mean_keep=round(sum(fmm) / len(fmm), 5),
                                   max_over_min=round(max(fmm) / max(min(fmm), 1e-9), 2))

    # ---- 4. greedy marginal coverage at the same budget (sum-maximising)
    fg = greedy(covs, f0)
    g_cov = [cov_at(s[l, h], m[l, h], fg[i]) for i, (l, h) in enumerate(cells)]
    res["greedy_marginal"] = dict(f=stats(fg), coverage=stats(g_cov), total_coverage=round(sum(g_cov), 3),
                                  mean_keep=round(sum(fg) / len(fg), 5))

    res["relations"] = dict(
        maxmin_f_vs_control_effective_keep=round(spearman(fmm, eff), 3),
        maxmin_f_vs_uniform_coverage=round(spearman(fmm, uni), 3),
        control_keep_vs_uniform_coverage=round(spearman(eff, uni), 3),
        maxmin_f_vs_control_coverage=round(spearman(fmm, ccov), 3),
    )
    res["reading"] = ("total_coverage is the statistic water-filling spends: control vs maxmin vs greedy at the same "
                      "budget. maxmin lifts the floor by construction; the question is what it pays for it.")
    res["table_maxmin"] = [round(x, 5) for x in fmm]
    res["table_greedy"] = [round(x, 5) for x in fg]

    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("table")}, indent=1))


if __name__ == "__main__":
    main()
