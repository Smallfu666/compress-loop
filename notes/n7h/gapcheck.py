#!/usr/bin/env python3
"""N7h gap check: is alpha=1e-5 real, or an artefact of an ADJACENT holdout?

The 6144/2048 holdout in run.py puts the evaluation positions immediately after the fit
positions. KV at adjacent positions is far more predictable than KV 8192 positions away, so
that holdout prefers less shrinkage than the real task can use. Here alpha is selected with a
2048-position GAP between fit and evaluation, which is the same *direction* as the real
train/test split, and the arm-A numbers are then re-read at that alpha.

    python notes/n7h/gapcheck.py
"""
import json
import os
import time

import torch

OUT = os.environ.get("N7H_OUT", "out/n7h")
CAP = os.environ.get(
    "N7H_CAP",
    os.path.expanduser("~/tmp/compress-hackathon-prep/kv1211/autocache-search/captured/generic16k.pt"),
)
NL, H, D = 36, 8, 128
NGRP, B = 8, 128
NFIT, NEV = 4096, 2048          # fit 0..4095, evaluate 6144..8191 -> gap 2048
GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def gcols(groups):
    return torch.cat([torch.arange(g * B, (g + 1) * B) for g in groups])


def main():
    from importlib import import_module
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    Cell = import_module("run").Cell

    g = torch.load(f"{OUT}/grams.pt", map_location="cpu", weights_only=False)
    # evaluation half is the existing Gh2 block (positions 6144..8191)
    Gh2, sh2 = g["Gh2"], g["sh2"]

    log("building fit Gram for positions 0..4095")
    sd = torch.load(CAP, map_location="cpu", mmap=True, weights_only=False)
    layers = sd["layers"]
    Gf = torch.zeros((NL, 2, NGRP * B, NGRP * B), dtype=torch.float32)
    sf = torch.zeros((NL, 2, NGRP * B), dtype=torch.float64)
    for l in range(NL):
        for j in range(2):
            z = layers[l][j][0].permute(1, 0, 2).reshape(16384, NGRP * B)
            zf = z[:NFIT].float()
            Gf[l, j] = zf.T @ zf
            sf[l, j] = zf.sum(0).double()
            del z, zf
    log("fit Gram done")

    fit, ev = {}, {}
    for l in range(NL):
        for j in range(2):
            fit[(l, j)] = Cell(Gf[l, j], Gf[l, j], sf[l, j], sf[l, j])
            e = Cell(Gh2[l, j], Gh2[l, j], sh2[l, j], sh2[l, j])
            e.mu = fit[(l, j)].mu
            ev[(l, j)] = e

    curve, t0 = {}, time.time()
    for a in GRID:
        vals = []
        for (l, j), c in fit.items():
            e = ev[(l, j)]
            for gg in range(NGRP):
                S = [x for x in range(NGRP) if x != gg]
                A, b = c.fit_ridge(S, gg, a)
                vals.append(e.r2(A, b, S, gg, e.ss_tot(gg)))
        curve[a] = float(torch.tensor(vals).mean())
        log(f"gap-selected alpha {a:g} -> {curve[a]:.4f}  ({time.time() - t0:.0f}s)")
    best = max(curve, key=curve.get)
    log("alpha by gap-aware selection:", best)

    # arm A at that alpha, on the real test half, plus ub7 at the same alpha
    cells = {}
    for l in range(NL):
        for j in range(2):
            cells[(l, j)] = Cell(g["Gtr"][l, j], g["Gte"][l, j], g["str"][l, j], g["ste"][l, j])
    D_ = [2, 5, 7]
    S = [x for x in range(NGRP) if x not in D_]
    out = {}
    for a in [best, 1e-5, 1e-4, 1e-3]:
        per = {}
        for gg in D_:
            v, u = [], []
            for (l, j), c in cells.items():
                tot = c.ss_tot(gg)
                A, b = c.fit_ridge(S, gg, a)
                v.append(c.r2(A, b, S, gg, tot))
                S7 = [x for x in range(NGRP) if x != gg]
                A7, b7 = c.fit_ridge(S7, gg, a)
                u.append(c.r2(A7, b7, S7, gg, tot))
            per[str(gg)] = dict(real=float(torch.tensor(v).mean()),
                                ub7=float(torch.tensor(u).mean()))
        out[str(a)] = per
        log(f"alpha {a:g} test: " + "  ".join(
            f"g{k} real={v['real']:.4f} ub7={v['ub7']:.4f}" for k, v in per.items()))

    torch.save(dict(curve={str(k): v for k, v in curve.items()}, best=best, test=out),
               f"{OUT}/gapcheck.pt")
    log("saved", f"{OUT}/gapcheck.pt")


if __name__ == "__main__":
    main()
