"""ds-r6a held-out check: does the per-coordinate allocation gain survive on rows it was not fitted on?

Even body rows fit the per-column (H, D) curves and pick the step; odd rows measure the rate and the MSE of the
same allocation.  Arm A (uniform step) is measured on the same odd rows.  If the gain survives, it is a property of
the distribution and not of the estimator.

Usage: .venv/bin/python kvhack/notes/r6a_holdout.py --rows 2048 --grid 16 --out /tmp/r6a_holdout.json
"""
import argparse
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "solutions"))
import v10  # noqa: E402
from r6a_probe import BIN_LO, BIN_HI, CAP, col_entropy, col_hist, coefficients, group_bits  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2048, help="body rows sampled per head; split in two halves")
    ap.add_argument("--step-k", type=float, default=1.6)
    ap.add_argument("--step-v", type=float, default=1.5)
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--out", default="/tmp/r6a_holdout.json")
    a = ap.parse_args()

    store = torch.load(os.path.join(CAP, "klt_v1.pt"), map_location="cpu", weights_only=True)
    kv = torch.load(os.path.join(CAP, "generic4k.pt"), map_location="cpu", weights_only=True)["layers"]
    _, fitvar = store["head_all"]
    Y = coefficients(store, kv, a.rows)
    n, H, d = Y[0][0].shape
    nf, ne = n // 2, n - n // 2
    print(f"layers={len(Y)} rows={n} fit={nf} eval={ne} heads={H} dim={d}", flush=True)

    steps_c = torch.exp(torch.linspace(math.log(0.15), math.log(8.0), a.grid, dtype=torch.float64))
    nblk, ncol = len(Y) * 2, H * d
    Hm = torch.zeros(nblk, a.grid + 1, ncol, dtype=torch.float64)
    Dm = torch.zeros(nblk, a.grid + 1, ncol, dtype=torch.float64)
    bitsA = sseA = 0.0
    SCALE = [1.0, 0.9, 0.82, 0.75, 0.68, 0.62]  # uniform step multipliers, for arm A's own RD curve
    sweep = [[0.0, 0.0] for _ in SCALE]
    Aeval = {}  # per (block, column) what arm A did, so the comparison is per value

    for bi, l in enumerate(sorted(Y)):
        for j in (0, 1):
            step = a.step_k if j == 0 else a.step_v
            sig = fitvar[l, j].double().clamp_min(1e-24).sqrt()
            y = Y[l][j]
            bA = (2 * (sig / step).log2()).round().long()
            cb = (bA >= BIN_LO).expand(n, H, d)
            grp = (bA.clamp(BIN_LO, BIN_HI) + 4 + 25 * j).expand(n, H, d)
            q = (y / step).round()
            # arm A on the eval rows only (odd rows, which the fit never sees), plus an RD sweep of the step
            ev = torch.zeros(n, dtype=torch.bool)
            ev[1::2] = True
            sym = q[cb & ev[:, None, None]]
            bitsA += group_bits(sym, grp[cb & ev[:, None, None]])
            sseA += float((y[ev] - (q * step)[ev]).pow(2).sum())
            for ti, t in enumerate(SCALE):
                st = step * t
                bt = (2 * (sig / st).log2()).round().long()
                cbt = (bt >= BIN_LO).expand(n, H, d)
                gt = (bt.clamp(BIN_LO, BIN_HI) + 4 + 25 * j).expand(n, H, d)
                qt = (y / st).round()
                sweep[ti][0] += group_bits(qt[cbt & ev[:, None, None]], gt[cbt & ev[:, None, None]])
                sweep[ti][1] += float((y[ev] - (qt * st)[ev]).pow(2).sum())
            # fit the curves on the even rows
            flat = y[0::2][:nf].reshape(nf, ncol)
            k = bi * 2 + j
            Hm[k, 0] = 0.0
            Dm[k, 0] = flat.pow(2).mean(0)
            for gi, s in enumerate(steps_c.tolist()):
                qc = (flat / s).round()
                Hm[k, gi + 1] = col_entropy(col_hist(qc, ncol))
                Dm[k, gi + 1] = (flat - qc * s).pow(2).mean(0)
        if l % 9 == 0:
            print(f"  layer {l}: bitsA_eval={bitsA/1e6:.3f}M sseA_eval={sseA:.4e}", flush=True)

    nvals_eval = ne * H * d * nblk
    curve = {f"{t:.4f}": dict(bits_per_value=sweep[i][0] / nvals_eval, mse=sweep[i][1] / nvals_eval)
             for i, t in enumerate(SCALE)}
    Hm *= nf  # the fit rate, in total bits for nf rows -- the allocation is chosen on this
    # ---- allocate on the fit curves, with the fit-side rate matched to A's eval-side rate per value ----
    target = bitsA / nvals_eval * (nf * H * d * nblk)
    lo, hi = 1e-9, 1e6
    for _ in range(80):
        lam = math.sqrt(lo * hi)
        idx = (Dm + lam * Hm).argmin(1)
        bits = float(torch.gather(Hm, 1, idx.unsqueeze(1)).sum())
        if bits > target:
            lo = lam
        else:
            hi = lam
    idx = (Dm + lam * Hm).argmin(1)

    # ---- evaluate the chosen allocation on the held-out rows ----
    bitsC = sseC = 0.0
    bitsC_step = bitsC_pair = 0.0  # same allocation, but with the coder's real context budget
    bitsC_uniform_rate = 0.0
    for bi, l in enumerate(sorted(Y)):
        for j in (0, 1):
            k = bi * 2 + j
            y = Y[l][j][1::2]
            flat = y.reshape(y.shape[0], ncol)
            st = torch.where(idx[k] == 0, torch.zeros(ncol, dtype=torch.float64),
                             steps_c[(idx[k] - 1).clamp_min(0)])
            q = torch.where(st > 0, (flat / st.clamp_min(1e-9)).round(), torch.zeros_like(flat))
            sseC += float((flat - q * st).pow(2).sum())
            for c in torch.unique(idx[k]).tolist():
                cols = idx[k] == c
                if c == 0:
                    continue
                bitsC += float(col_entropy(col_hist(q[:, cols], int(cols.sum()))).sum()) * ne
                qq = q[:, cols].long().reshape(-1)
                bitsC_step += group_bits(qq, torch.zeros_like(qq))
                # two-factor context: variance bin (as shipped) crossed with the chosen step index
                sigc = fitvar[l, j].double().clamp_min(1e-24).sqrt().reshape(-1)[cols]
                bc = ((2 * (sigc / steps_c[c - 1]).log2()).round().clamp(BIN_LO, BIN_HI).long() - BIN_LO)
                g2 = (bc * 16 + min(c, 15)).repeat_interleave(ne)
                bitsC_pair += group_bits(qq, g2, 25 * 16)
    out = dict(rows=n, fit=nf, eval=ne, steps=[a.step_k, a.step_v], grid=a.grid,
               uniform=dict(bits_per_value=bitsA / nvals_eval, mse=sseA / nvals_eval),
               per_coord=dict(bits_per_value=bitsC / nvals_eval, mse=sseC / nvals_eval),
               gain=1 - (sseC / nvals_eval) / (sseA / nvals_eval),
               rate_ratio=(bitsC / nvals_eval) / (bitsA / nvals_eval),
               per_coord_rate_models=dict(per_column=bitsC / nvals_eval, step_index=bitsC_step / nvals_eval,
                                          bin_x_step=bitsC_pair / nvals_eval),
               uniform_rd_curve=curve,
               chosen=dict(drop=float((idx == 0).double().mean()),
                           mean_step_ratio=float((steps_c[(idx - 1).clamp_min(0)]).mean())))
    out["uniform"]["rmse"] = math.sqrt(out["uniform"]["mse"])
    out["per_coord"]["rmse"] = math.sqrt(out["per_coord"]["mse"])
    print(json.dumps(out, indent=1))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
