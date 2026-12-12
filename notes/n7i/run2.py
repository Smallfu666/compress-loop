#!/usr/bin/env python3
"""N7i pass 2: lambda chosen on a train-only holdout, then the full evaluation.

Pass 1 (run.py) used lambda=1e-5, which was selected for a DENSE design where all 5 groups
are present at every position. The masked designs are different: with overlapping masks the
5 blocks are near-collinear and most rows are all-zero, so 1e-5 leaves the solve numerically
unstable and the test R2 came back at -1e8. Lambda is re-selected here per (mask, variant) on
positions 6144..8191 of the TRAIN half only, then the fit is redone on all of 0..8191.

    python notes/n7i/run2.py
"""
import json
import os
import time

import numpy as np
import torch

import run as R

OUT = R.OUT
CAP = R.CAP
NL, H, D = R.NL, R.H, R.D
NGRP, B, NPOS, NSINK, NTAIL = R.NGRP, R.B, R.NPOS, R.NSINK, R.NTAIL
DROPPED, KEPT = R.DROPPED, R.KEPT
NFIT, NEV = 6144, 2048
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
SEL_LAYERS = [0, 6, 12, 18, 24, 30]
ANCHORS = R.ANCHORS
log = R.log


def nearest(alive, targets):
    return R.nearest(alive, targets)


def _near(alive, idx):
    """Nearest surviving position for idx, searched ONLY inside idx's own contiguous range."""
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    return nearest(alive[lo:hi], idx - lo) + lo


def design(mask_l, zc, kind, tr_idx, te_idx, g=None, alive=None):
    """Design halves for the given index arrays. mask_l is one layer's [H, NPOS] mask."""
    xtr, xte = [], []
    for j in KEPT:
        al = mask_l[j].numpy()
        blk = zc[:, j * B:(j + 1) * B]
        if kind == "a":
            a = blk.index_select(0, torch.from_numpy(tr_idx)) * torch.from_numpy(al[tr_idx]).unsqueeze(1).float()
            b = blk.index_select(0, torch.from_numpy(te_idx)) * torch.from_numpy(al[te_idx]).unsqueeze(1).float()
        else:
            a = blk.index_select(0, torch.from_numpy(_near(al, tr_idx)))
            b = blk.index_select(0, torch.from_numpy(_near(al, te_idx)))
        xtr.append(a)
        xte.append(b)
    if kind == "own":
        blk = zc[:, g * B:(g + 1) * B]
        xtr = [blk.index_select(0, torch.from_numpy(_near(alive, tr_idx)))]
        xte = [blk.index_select(0, torch.from_numpy(_near(alive, te_idx)))]
    elif kind == "c":
        blk = zc[:, g * B:(g + 1) * B]
        xtr.append(blk.index_select(0, torch.from_numpy(_near(alive, tr_idx))))
        xte.append(blk.index_select(0, torch.from_numpy(_near(alive, te_idx))))
    return torch.cat(xtr, 1), torch.cat(xte, 1)


def anchor_alive(layers, l, g, fa):
    sc = (layers[l][0][0][g].float().pow(2).sum(-1)
          + layers[l][1][0][g].float().pow(2).sum(-1))
    body = sc[NSINK:].clone()
    body[-NTAIL:] = float("inf")
    an = torch.zeros(body.numel(), dtype=torch.bool)
    an[body.argsort(descending=True)[:int(round(fa * body.numel()))]] = True
    alive = np.zeros(NPOS, dtype=bool)
    alive[:NSINK] = True
    alive[NSINK:] = an.numpy()
    return alive


VARIANTS = ["a", "b", "c0.5", "c0.25"]


def kind_of(v):
    return v if v in ("a", "b") else "c"


def fa_of(v):
    import re
    return float(re.search(r"([\d.]+)$", v).group(1))


def main():
    t0 = time.time()
    M = torch.load(f"{OUT}/masks.pt", weights_only=False)
    sd = torch.load(CAP, map_location="cpu", mmap=True, weights_only=False)
    layers = sd["layers"]
    NTR = R.NTR
    TR, TE = np.arange(NTR), np.arange(NTR, NTR + R.NTE)

    # ---- stage 1: lambda on train[0:6144] -> train[6144:8192] ------------
    fit_idx, ev_idx = np.arange(NFIT), np.arange(NFIT, NFIT + NEV)
    curve = {}
    for mname, mask in M.items():
        for v in VARIANTS:
            acc = {a: [] for a in ALPHAS}
            for l in SEL_LAYERS:
                for kk in range(2):
                    z = layers[l][kk][0].permute(1, 0, 2).reshape(NPOS, NGRP * B).float()
                    zc = z - z[:NTR].mean(0)
                    for g in DROPPED:
                        yf = zc[fit_idx, g * B:(g + 1) * B]
                        ye = zc[ev_idx, g * B:(g + 1) * B]
                        al = anchor_alive(layers, l, g, fa_of(v)) if kind_of(v) == "c" else None
                        Xf, Xe = design(mask[l], zc, kind_of(v), fit_idx, ev_idx, g=g, alive=al)
                        for a in ALPHAS:
                            A, b = R.ridge_fit(Xf, yf, a)
                            ex = torch.from_numpy(al[ev_idx]) if al is not None else None
                            acc[a].append(R.evaluate(A, b, Xe, ye, torch.zeros(B), ex))
                    del z, zc
            curve[f"{mname}/{v}"] = {str(a): round(float(torch.tensor(acc[a]).mean()), 4) for a in ALPHAS}
            best = max(ALPHAS, key=lambda a: float(torch.tensor(acc[a]).mean()))
            curve[f"{mname}/{v}"]["best"] = best
            log(f"lambda {mname}/{v}: best {best:g} holdout R2 {curve[f'{mname}/{v}'][str(best)]:.4f} "
                f"({time.time() - t0:.0f}s)")

    # ---- stage 1b: lambda for the `own` (own-anchor only) designs ---------
    for mname, mask in M.items():
        for v in ("own0.5", "own0.25"):
            acc = {a: [] for a in ALPHAS}
            for l in SEL_LAYERS:
                for kk in range(2):
                    z = layers[l][kk][0].permute(1, 0, 2).reshape(NPOS, NGRP * B).float()
                    zc = z - z[:NTR].mean(0)
                    for g in DROPPED:
                        al = anchor_alive(layers, l, g, fa_of(v))
                        Xf, Xe = design(mask[l], zc, "own", fit_idx, ev_idx, g=g, alive=al)
                        yf = zc[fit_idx, g * B:(g + 1) * B]
                        ye = zc[ev_idx, g * B:(g + 1) * B]
                        for a in ALPHAS:
                            A, b = R.ridge_fit(Xf, yf, a)
                            acc[a].append(R.evaluate(A, b, Xe, ye, torch.zeros(B),
                                                     torch.from_numpy(al[ev_idx])))
                    del z, zc
            curve[f"{mname}/{v}"] = {str(a): round(float(torch.tensor(acc[a]).mean()), 4) for a in ALPHAS}
            best = max(ALPHAS, key=lambda a: float(torch.tensor(acc[a]).mean()))
            curve[f"{mname}/{v}"]["best"] = best
            log(f"lambda {mname}/{v}: best {best:g} holdout R2 {curve[f'{mname}/{v}'][str(best)]:.4f}")

    # ---- stage 2: full train, test ---------------------------------------
    rows, avail = [], {}
    for mname, mask in M.items():
        av = []
        for l in range(NL):
            for kk in range(2):
                z = layers[l][kk][0].permute(1, 0, 2).reshape(NPOS, NGRP * B).float()
                zc = z - z[:NTR].mean(0)
                av.append(float((mask[l][KEPT][:, NTR:].any(0)).float().mean()))
                for g in DROPPED:
                    ytr = zc[:NTR, g * B:(g + 1) * B]
                    yte = zc[NTR:, g * B:(g + 1) * B]
                    for v in VARIANTS:
                        lam = curve[f"{mname}/{v}"]["best"]
                        al = anchor_alive(layers, l, g, fa_of(v)) if kind_of(v) == "c" else None
                        Xtr, Xte = design(mask[l], zc, kind_of(v), TR, TE, g=g, alive=al)
                        A, b = R.ridge_fit(Xtr, ytr, lam)
                        ex = torch.from_numpy(al[NTR:]) if al is not None else None
                        rows.append((mname, v, l, kk, g, R.evaluate(A, b, Xte, yte, torch.zeros(B), ex)))
                    for v in ("own0.5", "own0.25"):
                        al = anchor_alive(layers, l, g, fa_of(v))
                        Xtr, Xte = design(mask[l], zc, "own", TR, TE, g=g, alive=al)
                        A, b = R.ridge_fit(Xtr, ytr, curve[f"{mname}/{v}"]["best"])
                        rows.append((mname, v, l, kk, g,
                                     R.evaluate(A, b, Xte, yte, torch.zeros(B),
                                                torch.from_numpy(al[NTR:]))))
                del z, zc
            if l % 12 == 11:
                log(f"{mname} layer {l + 1}/{NL} ({time.time() - t0:.0f}s)")
        avail[mname] = float(np.mean(av))
    torch.save(dict(masks=R_torch_load(f"{OUT}/results.pt")["masks"], rows=rows, curve=curve,
                    avail=avail, keep=R.KEEP, dropped=DROPPED, anchors=ANCHORS,
                    alphas=ALPHAS, sel_layers=SEL_LAYERS), f"{OUT}/results2.pt")
    log("saved", f"{OUT}/results2.pt", f"({time.time() - t0:.0f}s)")


def R_torch_load(p):
    return torch.load(p, weights_only=False)


if __name__ == "__main__":
    main()
