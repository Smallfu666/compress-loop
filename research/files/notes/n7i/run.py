#!/usr/bin/env python3
"""N7i: drop head groups AND keep only a row subset. Can the survivors rebuild the dropped group?

CPU only, 0 SU. Train = positions 0..8191, test = 8192..16383 of generic16k.pt.
Selection is v10's: body = positions NSINK.., tail forced, ONE global top-k over all
(layer, head, token) slots at keep=0.18, one mask shared by K and V.

DEVIATION, declared: v10's score is a linear read of the HIDDEN STATE (KVzap), and the
capture holds KV only. The score here is the KV slot norm, sqrt(|K|^2+|V|^2). Because the
answer depends on how much the 8 heads' kept sets OVERLAP, the mask is bracketed:
`shared` (every head keeps the same tokens - the best case) and `indep` (independent random
per head - the worst case). The proxy sits between them.

    python notes/n7i/run.py
"""
import json
import os
import time

import numpy as np
import torch

OUT = os.environ.get("N7I_OUT", "out/n7i")
CAP = os.environ.get(
    "N7I_CAP",
    os.path.expanduser("~/tmp/compress-hackathon-prep/kv1211/autocache-search/captured/generic16k.pt"),
)
NL, H, D = 36, 8, 128
NGRP, B = 8, 128
NTR, NTE, NPOS = 8192, 8192, 16384
NSINK, NTAIL = 4, 128          # v10: SINK=4 outside the transform, TAIL=128 forced
KEEP = 0.18                    # as instructed
DROPPED = [2, 5, 7]
KEPT = [g for g in range(NGRP) if g not in DROPPED]
LAM = 1e-5                     # selected last round by two train-only protocols
LAMS = [1e-4, 1e-5, 1e-6]
ANCHORS = [0.5, 0.25]

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
TR = np.arange(NTR)
TE = np.arange(NTR, NTR + NTE)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ------------------------------------------------------------------ masks
def slot_scores():
    """sqrt(|K|^2 + |V|^2) per (layer, head, token): the proxy for the KVzap score."""
    log("scoring slots")
    sd = torch.load(CAP, map_location="cpu", mmap=True, weights_only=False)
    layers = sd["layers"]
    S = torch.zeros((NL, H, NPOS), dtype=torch.float32)
    for l in range(NL):
        for j in range(2):
            z = layers[l][j][0].float()
            S[l] += z.pow(2).sum(-1)
            del z
        S[l] = S[l].sqrt()
    return S


def global_topk(body_scores):
    """v10 _select: tail forced to +inf, one top-k over every (layer, head, body token)."""
    body = body_scores.clone()
    body[:, :, -NTAIL:] = float("inf")
    flat = body.reshape(-1)
    m = min(flat.numel(), int(round(KEEP * flat.numel())))
    keep = torch.zeros(flat.numel(), dtype=torch.bool)
    keep[flat.argsort(descending=True)[:m]] = True
    return keep.view(body.shape)


def full_mask(body_mask):
    m = torch.ones((NL, H, NPOS), dtype=torch.bool)   # sink always present
    m[:, :, NSINK:] = body_mask
    return m


def masks():
    S = slot_scores()
    out = {"proxy": full_mask(global_topk(S[:, :, NSINK:]))}
    sh = S.mean(1, keepdim=True).expand(NL, H, NPOS).contiguous()
    out["shared"] = full_mask(global_topk(sh[:, :, NSINK:]))
    g = torch.Generator().manual_seed(20261213)
    out["indep"] = full_mask(global_topk(torch.rand((NL, H, NPOS - NSINK), generator=g)))
    return out


def nearest(alive, targets):
    pos = np.flatnonzero(alive)
    if pos.size == 0:
        return targets.copy()
    k = np.searchsorted(pos, targets)
    lo = pos[np.clip(k - 1, 0, pos.size - 1)]
    hi = pos[np.clip(k, 0, pos.size - 1)]
    return np.where(np.abs(targets - lo) <= np.abs(hi - targets), lo, hi)


def overlap(mask):
    js = []
    m_all = mask.numpy()
    for l in range(NL):
        m = m_all[l]
        for a in range(H):
            for b in range(a + 1, H):
                js.append(np.logical_and(m[a], m[b]).sum() / max(np.logical_or(m[a], m[b]).sum(), 1))
    return float(np.mean(js))


# ------------------------------------------------------------------ fit
def ridge_fit(Xtr, ytr, lam):
    mu, my = Xtr.mean(0), ytr.mean(0)
    Xc, yc = Xtr - mu, ytr - my
    sig = Xc.pow(2).mean(0).sqrt().clamp_min(1e-12)
    tau = yc.pow(2).mean(0).sqrt().clamp_min(1e-12)
    Xs, ys = Xc / sig, yc / tau
    W = torch.linalg.solve(Xs.T @ Xs + lam * Xtr.shape[0] * torch.eye(Xtr.shape[1]), Xs.T @ ys)
    A = (W.T * tau[:, None]) / sig[None, :]
    return A, my - A @ mu


def evaluate(A, b, Xte, yte, mu_y, exact_rows=None):
    r = yte - (Xte @ A.T + b)
    tot = (yte - mu_y).pow(2).sum().item()
    sse = r.pow(2).sum().item() if exact_rows is None else r[~exact_rows].pow(2).sum().item()
    return 1.0 - sse / tot


def blocks(mask, z, kind):
    """mask is one layer's [H, NPOS]. Design halves for the 5 kept groups. kind 'a': same position, missing -> mean.
    kind 'b': per group, the nearest position where that group survived."""
    xtr, xte = [], []
    for j in KEPT:
        alive = mask[j].numpy()
        blk = z[:, j * B:(j + 1) * B]
        if kind == "a":
            a, b = blk.index_select(0, torch.from_numpy(TR)), blk.index_select(0, torch.from_numpy(TE))
            a = a * torch.from_numpy(alive[TR]).unsqueeze(1).float()
            b = b * torch.from_numpy(alive[TE]).unsqueeze(1).float()
        else:
            a = blk.index_select(0, torch.from_numpy(nearest(alive[:NTR], TR)))
            b = blk.index_select(0, torch.from_numpy(nearest(alive[NTR:], TE - NTR) + NTR))
        xtr.append(a)
        xte.append(b)
    return torch.cat(xtr, 1), torch.cat(xte, 1)


def own_block(z, g, alive):
    blk = z[:, g * B:(g + 1) * B]
    return (blk.index_select(0, torch.from_numpy(nearest(alive[:NTR], TR))),
            blk.index_select(0, torch.from_numpy(nearest(alive[NTR:], TE - NTR) + NTR)))


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    M = masks()
    info = {}
    for k, v in M.items():
        kept = int(v[:, :, NSINK:].sum())
        dd = int(v[:, DROPPED, NSINK:].sum())
        info[k] = dict(overlap=round(overlap(v), 4), kept_rows=kept,
                       kept_rows_dropped_heads=dd, row_share_of_dropped=round(dd / kept, 4),
                       per_head_rows=[int(v[:, h, NSINK:].sum()) for h in range(H)])
    log("masks", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_head_rows"}
                             for k, v in info.items()}))
    torch.save(M, f"{OUT}/masks.pt")

    sd = torch.load(CAP, map_location="cpu", mmap=True, weights_only=False)
    layers = sd["layers"]
    rows = []   # (mask, variant, layer, kind, group, r2)

    for mname, mask in M.items():
        full = mname == "proxy"          # brackets only need a and b
        for l in range(NL):
            for kk in range(2):
                z = layers[l][kk][0].permute(1, 0, 2).reshape(NPOS, NGRP * B).float()
                mu = z[:NTR].mean(0)
                zc = z - mu
                Xa = blocks(mask[l], zc, "a")
                Xb = blocks(mask[l], zc, "b")
                for g in DROPPED:
                    ytr = zc[:NTR, g * B:(g + 1) * B]
                    yte = zc[NTR:, g * B:(g + 1) * B]
                    muy = torch.zeros(B)
                    for vname, X in (("a", Xa), ("b", Xb)):
                        A, b = ridge_fit(X[0], ytr, LAM)
                        rows.append((mname, vname, l, kk, g, evaluate(A, b, X[1], yte, muy)))
                        if full and vname == "b":
                            for lm in LAMS:
                                if lm != LAM:
                                    A2, b2 = ridge_fit(X[0], ytr, lm)
                                    rows.append((mname, f"b_lam{lm:g}", l, kk, g,
                                                 evaluate(A2, b2, X[1], yte, muy)))
                    if not full:
                        continue
                    for fa in ANCHORS:
                        sc = (layers[l][0][0][g].float().pow(2).sum(-1)
                              + layers[l][1][0][g].float().pow(2).sum(-1))
                        body = sc[NSINK:].clone()
                        body[-NTAIL:] = float("inf")
                        an = torch.zeros(body.numel(), dtype=torch.bool)
                        an[body.argsort(descending=True)[:int(round(fa * body.numel()))]] = True
                        alive = np.zeros(NPOS, dtype=bool)
                        alive[:NSINK] = True
                        alive[NSINK:] = an.numpy()
                        ex = torch.from_numpy(alive[NTR:])
                        otr, ote = own_block(zc, g, alive)
                        A, b = ridge_fit(Xb[0], ytr, LAM)
                        rows.append((mname, f"c{fa}", l, kk, g, evaluate(A, b, Xb[1], yte, muy, ex)))
                        A2, b2 = ridge_fit(otr, ytr, LAM)
                        rows.append((mname, f"own{fa}", l, kk, g, evaluate(A2, b2, ote, yte, muy, ex)))
                del z, zc, Xa, Xb
            if l % 6 == 5:
                log(f"{mname} layer {l + 1}/{NL}  {time.time() - t0:.0f}s")

    torch.save(dict(masks=info, rows=rows, keep=KEEP, dropped=DROPPED, lam=LAM, lams=LAMS,
                    anchors=ANCHORS), f"{OUT}/results.pt")
    log("saved", f"{OUT}/results.pt", f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
