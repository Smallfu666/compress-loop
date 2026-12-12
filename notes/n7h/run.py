#!/usr/bin/env python3
"""N7h: can a FIXED matrix rebuild a dropped KV head group?

CPU only, 0 SU. Train = positions 0..8191, test = 8192..16383 of generic16k.pt.
Per (layer, kind, dropped group) one ridge matrix W is fit on train only; every number
reported comes from test. See notes/n7h.md for the pre-registered decision line.

    python notes/n7h/run.py grams      # pass 1: train/test Grams (writes out/n7h/grams.pt)
    python notes/n7h/run.py analyse    # pass 2: arms, baselines, per-layer spread
"""
import argparse
import itertools
import json
import math
import os
import random
import sys
import time

import torch

CAP = os.environ.get(
    "N7H_CAP",
    os.path.expanduser("~/tmp/compress-hackathon-prep/kv1211/autocache-search/captured/generic16k.pt"),
)
OUT = os.environ.get("N7H_OUT", "out/n7h")
NL, H, D = 36, 8, 128
NTR, NTE = 8192, 8192
NHOLD = 6144  # lambda is chosen on train[NHOLD:], never on test
NGRP = H
B = D  # block width

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def gcols(groups):
    """Column indices of the given head groups in the [pos, 8*128] layout."""
    return torch.cat([torch.arange(g * B, (g + 1) * B) for g in groups])


# ---------------------------------------------------------------- pass 1: Grams
def build_grams():
    os.makedirs(OUT, exist_ok=True)
    log("loading", CAP)
    sd = torch.load(CAP, map_location="cpu", mmap=True, weights_only=False)
    layers = sd["layers"]
    assert len(layers) == NL, len(layers)

    Gtr = torch.zeros((NL, 2, NGRP * B, NGRP * B), dtype=torch.float32)
    Gte = torch.zeros_like(Gtr)
    Gh1 = torch.zeros_like(Gtr)
    Gh2 = torch.zeros_like(Gtr)
    sh1 = torch.zeros((NL, 2, NGRP * B), dtype=torch.float64)
    sh2 = torch.zeros_like(sh1)
    str_ = torch.zeros((NL, 2, NGRP * B), dtype=torch.float64)
    ste = torch.zeros_like(str_)

    t0 = time.time()
    for l in range(NL):
        for j in range(2):
            t = layers[l][j]
            assert t.shape == (1, H, NTR + NTE, D), tuple(t.shape)
            z = t[0].permute(1, 0, 2).reshape(NTR + NTE, NGRP * B).float()
            ztr, zte = z[:NTR], z[NTR:]
            Gtr[l, j] = ztr.T @ ztr
            h1, h2 = ztr[:NHOLD], ztr[NHOLD:]
            Gh1[l, j] = h1.T @ h1
            Gh2[l, j] = h2.T @ h2
            sh1[l, j] = h1.sum(0).double()
            sh2[l, j] = h2.sum(0).double()
            Gte[l, j] = zte.T @ zte
            str_[l, j] = ztr.sum(0).double()
            ste[l, j] = zte.sum(0).double()
            del z, ztr, zte
        if l % 6 == 5:
            log(f"grams {l + 1}/{NL}  {time.time() - t0:.1f}s")
    torch.save(dict(Gtr=Gtr, Gte=Gte, str=str_, ste=ste, ntr=NTR, nte=NTE,
                    Gh1=Gh1, Gh2=Gh2, sh1=sh1, sh2=sh2), f"{OUT}/grams.pt")
    log(f"grams done in {time.time() - t0:.1f}s -> {OUT}/grams.pt")


# ---------------------------------------------------------------- the estimator
class Cell:
    """Raw train/test Grams of one (layer, kind), plus the SSE arithmetic."""

    def __init__(self, Gtr, Gte, str_, ste):
        self.Gtr = Gtr.double()
        self.Gte = Gte.double()
        self.mu = str_ / NTR            # [1024] train mean
        self.s_te = ste                 # [1024] sum of test rows
        self.s_tr = str_

    def mu_of(self, cols):
        return self.mu[cols]

    def ss_tot(self, g):
        """||x_g - mu_g||^2 over the test positions."""
        c = gcols([g])
        Ug = self.Gte[c][:, c]
        sg = self.s_te[c]
        mug = self.mu[c]
        return (
            Ug.trace().item()
            - 2 * (mug * sg).sum().item()
            + NTE * (mug * mug).sum().item()
        )

    def sse(self, A, b, S, g):
        """SSE of y = A x_S + b on the test positions, from the raw Grams."""
        cS, cg = gcols(S), gcols([g])
        U_SS = self.Gte[cS][:, cS]
        U_Sg = self.Gte[cS][:, cg]
        U_gg = self.Gte[cg][:, cg]
        s_S, s_g = self.s_te[cS], self.s_te[cg]
        return (
            U_gg.trace().item()
            - 2 * (A @ U_Sg).trace().item()
            + (A @ U_SS * A).sum().item()
            - 2 * (b * (s_g - A @ s_S)).sum().item()
            + NTE * (b * b).sum().item()
        )

    def r2(self, A, b, S, g, tot=None):
        tot = self.ss_tot(g) if tot is None else tot
        return 1.0 - self.sse(A, b, S, g) / tot

    # --- predictors -------------------------------------------------------
    def fit_ridge(self, S, g, alpha=1e-3):
        """Ridge of x_g on the kept groups at the same position, columns standardised."""
        cS, cg = gcols(S), gcols([g])
        muS, mug = self.mu[cS], self.mu[cg]
        p = cS.numel()
        Bc = self.Gtr[cS][:, cS] - NTR * torch.outer(muS, muS)
        Cc = self.Gtr[cS][:, cg] - NTR * torch.outer(muS, mug)
        Yc = self.Gtr[cg][:, cg] - NTR * torch.outer(mug, mug)
        sig = Bc.diagonal().clamp_min(1e-24).sqrt()          # train std per feature
        tau = Yc.diagonal().clamp_min(1e-24).sqrt()          # train std per target dim
        Bs = Bc / sig[:, None] / sig[None, :]
        Cs = Cc / sig[:, None] / tau[None, :]
        lam = alpha * NTR
        Wp = torch.linalg.solve(Bs + lam * torch.eye(p, dtype=torch.float64), Cs)  # [p,128]
        A = (Wp.T * tau[:, None]) / sig[None, :]              # [128,p] unscaled
        b = mug - A @ muS
        return A, b

    def fit_eqaffine(self, S, g):
        """equal-weight mean of the kept groups, then a per-dim scale and offset."""
        cS, cg = gcols(S), gcols([g])
        nS = len(S)
        W = torch.zeros(B, cS.numel(), dtype=torch.float64)
        for i in range(B):
            for k in range(nS):
                W[i, k * B + i] = 1.0 / nS
        # regress x_g on m = W x_S, per dim: y = a*m + c
        muS, mug = self.mu[cS], self.mu[cg]
        U_SS = self.Gtr[cS][:, cS]
        U_Sg = self.Gtr[cS][:, cg]
        s_S, s_g = self.s_tr[cS], self.s_tr[cg]
        mbar = W @ muS                       # E[m] on train
        # per-dim moments of m and y on train
        emm = (W @ U_SS * W).sum(1)          # sum_t m^2
        emy = (W @ U_Sg).diagonal()          # sum_t m_i*y_i per dim -> [128]
        n = NTR
        cov = emy - n * mbar * mug
        var = emm - n * mbar * mbar
        a = cov / var.clamp_min(1e-24)
        c = mug - a * mbar
        A = a[:, None] * W
        return A, c


def eqmean(S, g, cell):
    """Raw equal-weight mean of the kept groups: A = W, b = 0. No fitted parameter."""
    cS = gcols(S)
    nS = len(S)
    W = torch.zeros(B, cS.numel(), dtype=torch.float64)
    for i in range(B):
        for k in range(nS):
            W[i, k * B + i] = 1.0 / nS
    return W, torch.zeros(B, dtype=torch.float64)


def meanpred(g, cell):
    """Predict the train mean: A = 0 on the group's own columns, b = mu. R2 must be exactly 0."""
    return torch.zeros(B, B, dtype=torch.float64), cell.mu[gcols([g])]


# ---------------------------------------------------------------- arms
ARMS = {
    "A_257": [2, 5, 7],
    "B_157": [1, 5, 7],
    "B_247": [2, 4, 7],
    "B_256": [2, 5, 6],
}
_rng = random.Random("n7g-control")
ALL_TRIPLES = [tuple(sorted(c)) for c in itertools.combinations(range(NGRP), 3)]
_CTRL = [_rng.sample(range(NGRP), 3) for _ in range(2)]
ARMS["C_1"] = sorted(_CTRL[0])
ARMS["C_2"] = sorted(_CTRL[1])



ALPHA_GRID = [1e-7, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]


def select_alpha():
    """Choose one alpha on train[NHOLD:] only. Test positions are never touched here."""
    g = torch.load(f"{OUT}/grams.pt", map_location="cpu", weights_only=False)
    Gh1, Gh2, sh1, sh2 = g["Gh1"], g["Gh2"], g["sh1"], g["sh2"]
    fit, ev = {}, {}
    for l in range(NL):
        for j in range(2):
            fit[(l, j)] = Cell(Gh1[l, j], Gh1[l, j], sh1[l, j], sh1[l, j])
            e = Cell(Gh2[l, j], Gh2[l, j], sh2[l, j], sh2[l, j])
            e.mu = fit[(l, j)].mu  # holdout denominator uses the FIT half's mean
            ev[(l, j)] = e
    t0 = time.time()
    out = {}
    for a in ALPHA_GRID:
        vals = []
        for (l, j), c in fit.items():
            e = ev[(l, j)]
            for gg in range(NGRP):
                S = [x for x in range(NGRP) if x != gg]
                A, b = c.fit_ridge(S, gg, a)
                tot = e.ss_tot(gg)
                vals.append(e.r2(A, b, S, gg, tot))
        out[a] = float(torch.tensor(vals).mean())
        log(f"alpha {a:g} holdout R2 {out[a]:.4f}  ({time.time() - t0:.0f}s)")
    best = max(out, key=out.get)
    return dict(grid={str(k): v for k, v in out.items()}, best=best)


def analyse():
    t0 = time.time()
    g = torch.load(f"{OUT}/grams.pt", map_location="cpu", weights_only=False)
    Gtr, Gte, str_, ste = g["Gtr"], g["Gte"], g["str"], g["ste"]
    cells = {}
    for l in range(NL):
        for j in range(2):
            cells[(l, j)] = Cell(Gtr[l, j], Gte[l, j], str_[l, j], ste[l, j])
    log(f"cells loaded {time.time() - t0:.1f}s")

    # ---- instrument checks ------------------------------------------------
    checks = {}
    c0 = cells[(0, 0)]
    checks["mean_r2_is_zero"] = max(
        abs(c0.r2(*meanpred(gg, c0), [gg], gg)) for gg in range(NGRP)
    )
    # rank-128 identity: predict group g from a set that CONTAINS g -> R2 must be 1
    Sself = [0, 1, 2, 3, 4, 5, 6, 7]
    checks["self_predict_r2"] = c0.r2(*_identity(Sself, 0), Sself, 0)
    log("checks", json.dumps(checks))

    # ---- direct brute-force check of the Gram SSE on one cell ------------
    direct = direct_check(cells[(17, 0)], 17, 0, [2, 5, 7])
    log("direct check", json.dumps(direct))

    # ---- lambda chosen on train only -------------------------------------
    lamsel = select_alpha()
    abest = lamsel["best"]
    log("alpha selected on train holdout:", abest)

    # ---- ridge vs baselines, per arm -------------------------------------
    alphas = [1e-4, 1e-3, 1e-2, 1e-1]
    res = {}
    for name, D_ in ARMS.items():
        D_ = list(D_)
        S = [x for x in range(NGRP) if x not in D_]
        rows = []
        for (l, j), c in cells.items():
            for gg in D_:
                tot = c.ss_tot(gg)
                A, b = c.fit_ridge(S, gg, 1e-3)
                r_ridge = c.r2(A, b, S, gg, tot)
                As, bs = c.fit_ridge(S, gg, abest)
                r_sel = c.r2(As, bs, S, gg, tot)
                Asq, bsq = _q8(As, bs, S, c, gg)
                r_sel_q8 = c.r2(Asq, bsq, S, gg, tot)
                Aq, bq = _q8(A, b, S, c, gg)
                r_q8 = c.r2(Aq, bq, S, gg, tot)
                Aa, ca = c.fit_eqaffine(S, gg)
                r_eqaff = c.r2(Aa, ca, S, gg, tot)
                Ae, be = eqmean(S, gg, c)
                r_eqmean = c.r2(Ae, be, S, gg, tot)
                r_mean = c.r2(*meanpred(gg, c), [gg], gg, tot)
                # upper bound: rebuild from the other 7 groups
                S7 = [x for x in range(NGRP) if x != gg]
                A7, b7 = c.fit_ridge(S7, gg, 1e-3)
                r_ub7 = c.r2(A7, b7, S7, gg, tot)
                row = dict(
                    layer=l, kind="K" if j == 0 else "V", group=gg,
                    r2_ridge=r_ridge, r2_ridge_int8=r_q8,
                    r2_sel=r_sel, r2_sel_int8=r_sel_q8, r2_eqaffine=r_eqaff,
                    r2_eqmean=r_eqmean, r2_mean=r_mean, r2_ub7=r_ub7,
                )
                rows.append(row)
        res[name] = dict(dropped=D_, kept=S, rows=rows)
        log(f"arm {name} drop={D_} done {time.time() - t0:.1f}s")

    # ---- lambda sensitivity on arm A only (reported, never selected) -----
    lam = {}
    for a in alphas:
        vals = []
        for (l, j), c in cells.items():
            for gg in ARMS["A_257"]:
                tot = c.ss_tot(gg)
                A, b = c.fit_ridge([0, 1, 3, 4, 6], gg, a)
                vals.append(c.r2(A, b, [0, 1, 3, 4, 6], gg, tot))
        lam[str(a)] = float(torch.tensor(vals).mean())
    log("lambda", json.dumps(lam))

    # ---- all 56 triples ---------------------------------------------------
    prev = f"{OUT}/results.pt"
    if os.path.exists(prev) and "--no-sweep" in sys.argv:
        sweep = torch.load(prev, weights_only=False)["sweep"]
        log("reused sweep from", prev)
    else:
        sweep = run_sweep(cells)
    log(f"sweep ready {time.time() - t0:.0f}s")

    torch.save(dict(arms=res, lam=lam, lamsel=lamsel, sweep=sweep, checks=checks,
                    direct=direct), f"{OUT}/results.pt")
    log("saved", f"{OUT}/results.pt")


def run_sweep(cells):
    sweep = []
    for T in ALL_TRIPLES:
        S = [x for x in range(NGRP) if x not in T]
        per_g, allv = {}, []
        for gg in T:
            vals = []
            for (l, j), c in cells.items():
                tot = c.ss_tot(gg)
                A, b = c.fit_ridge(S, gg, 1e-3)
                vals.append(c.r2(A, b, S, gg, tot))
            per_g[str(gg)] = float(torch.tensor(vals).mean())
            allv += vals
        sweep.append(dict(triple=list(T), r2=float(torch.tensor(allv).mean()), per_group=per_g))
    sweep.sort(key=lambda r: -r["r2"])
    return sweep


def _identity(S, g):
    """A = identity on group g's own block inside S, b = 0 -> exact reconstruction, R2 = 1."""
    pos = S.index(g)
    A = torch.zeros(B, len(S) * B, dtype=torch.float64)
    A[:, pos * B:(pos + 1) * B] = torch.eye(B, dtype=torch.float64)
    return A, torch.zeros(B, dtype=torch.float64)


def _q8(A, b, S, c, g):
    """int8 quantise W per output row; b and the means stay float."""
    s = A.abs().amax(1, keepdim=True).clamp_min(1e-24) / 127.0
    return torch.round(A / s) * s, b


def direct_check(c, l, j, D_):
    """Brute-force float32 reconstruction error, to validate the Gram algebra."""
    sd = torch.load(CAP, map_location="cpu", mmap=True, weights_only=False)
    t = sd["layers"][l][j]
    z = t[0].permute(1, 0, 2).reshape(NTR + NTE, NGRP * B).float()
    ztr, zte = z[:NTR].double(), z[NTR:].double()
    S = [x for x in range(NGRP) if x not in D_]
    cS = gcols(S)
    out = {}
    for gg in D_:
        cg = gcols([gg])
        A, b = c.fit_ridge(S, gg, 1e-3)
        pred = zte[:, cS] @ A.T + b
        sse = ((zte[:, cg] - pred) ** 2).sum().item()
        mu = ztr[:, cg].mean(0)
        tot = ((zte[:, cg] - mu) ** 2).sum().item()
        out[str(gg)] = dict(r2_direct=1 - sse / tot, r2_gram=c.r2(A, b, S, gg))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["grams", "analyse"])
    ap.add_argument("--no-sweep", action="store_true")
    a = ap.parse_args()
    if a.stage == "grams":
        build_grams()
    else:
        analyse()
