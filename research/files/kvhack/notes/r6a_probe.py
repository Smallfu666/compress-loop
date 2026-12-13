"""ds-r6a CPU probe: is there anything left in per-coordinate step allocation (step ~ sigma_i)?

Three arms on the same captured coefficients, at the same total rate:

  A  uniform step, as v10 ships it (`_groups` picks the coded columns and the rANS group from the fitted var)
  B  step_i ~ sigma_i (classic transform-coding allocation), rate matched to A by one global scale
  C  best possible per-coordinate allocation: minimise sum D_i s.t. sum H_i = R_A, per column, on a step grid
     (Lagrangian on each column's own empirical (H, D) curve -- the ceiling of the whole axis)

Rate = ideal group-conditional entropy, which is what tcoder's 12-bit rANS reaches to within ~0.1%
(checked against tcoder.encode on one block, see --check).  MSE counts the columns the code mask drops, which
reconstruct to 0.

Usage: .venv/bin/python kvhack/notes/r6a_probe.py --rows 1024 --out /tmp/r6a.json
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

CAP = os.environ.get("KVH_CAPTURED", os.path.expanduser("~/tmp/compress-hackathon-prep/kv1211/autocache-search/captured"))
BIN_LO, BIN_HI = v10.BIN_LO, v10.BIN_HI
NGRP = v10.NGRP
RAD = 96  # symbol radius for the entropy histograms


def group_bits(sym, grp, ngrp=NGRP):
    """Ideal group-conditional entropy of `sym` under `grp`, in bits. One bincount over (group, symbol)."""
    if sym.numel() == 0:
        return 0.0
    idx = grp.long() * (2 * RAD + 1) + (sym.long() + RAD).clamp_(0, 2 * RAD)
    counts = torch.bincount(idx, minlength=ngrp * (2 * RAD + 1)).double()
    counts = counts.view(ngrp, 2 * RAD + 1)
    tot = counts.sum(1)
    p = counts / tot.clamp_min(1).unsqueeze(1)
    h = -torch.where(p > 0, p * p.log2(), torch.zeros_like(p)).sum(1)
    # Miller-Madow: the plug-in entropy of a finite sample is biased low by ~(K-1)/(2N ln2).
    h = h + ((p > 0).sum(1) - 1).clamp_min(0) / (2 * tot.clamp_min(1) * math.log(2))
    return float((h * tot).sum())


def col_hist(q, ncol):
    """[ncol, 2*RAD+1] counts of the integer symbols of q [n, ncol]."""
    nb = 2 * RAD + 1
    idx = (torch.arange(ncol).view(1, -1) * nb) + (q.long() + RAD).clamp_(0, nb - 1)
    return torch.bincount(idx.reshape(-1), minlength=ncol * nb).view(ncol, nb).double()


def col_entropy(counts):
    """Plug-in per-column entropy with the Miller-Madow bias correction (K-1)/(2N ln2) bits."""
    tot = counts.sum(1, keepdim=True)
    p = counts / tot.clamp_min(1)
    h = -torch.where(p > 0, p * p.log2(), torch.zeros_like(p)).sum(1)
    return h + ((p > 0).sum(1) - 1).clamp_min(0) / (2 * tot.clamp_min(1).squeeze(1) * math.log(2))


def coefficients(store, kv, rows):
    """{l: [K, V]} of y [rows, H, d] float64: v10's per-head centre/scale, then the fitted basis."""
    basis, _ = store["head_all"]
    out = {}
    for l in range(len(kv)):
        pair = []
        for j in (0, 1):
            raw = kv[l][j][0].float().transpose(0, 1)  # [tokens, heads, dim], post-RoPE
            if j == 0:
                cos, sin = v10.rope_cos_sin(raw.shape[0], raw.shape[2], "cpu")
                raw = v10.rope(raw, cos, sin, inverse=True)
            body = raw[v10.SINK:]
            mu = body.mean(0)
            s = (body - mu).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
            x = (body - mu) / s[None, :, None]
            if x.shape[0] > rows:
                # spread the sample over the whole sequence, not just its first rows
                x = x[torch.linspace(0, x.shape[0] - 1, rows).round().long()]
            B = basis[l, j].double()
            y = torch.empty(x.shape[0], x.shape[1], x.shape[2], dtype=torch.float64)
            for h in range(B.shape[0]):
                y[:, h] = x[:, h].double() @ B[h]
            pair.append(y)
        out[l] = pair
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1024)
    ap.add_argument("--step-k", type=float, default=1.6)
    ap.add_argument("--step-v", type=float, default=1.5)
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--out", default="/tmp/r6a.json")
    a = ap.parse_args()

    store = torch.load(os.path.join(CAP, "klt_v1.pt"), map_location="cpu", weights_only=True)
    kv = torch.load(os.path.join(CAP, "generic4k.pt"), map_location="cpu", weights_only=True)["layers"]
    _, fitvar = store["head_all"]
    Y = coefficients(store, kv, a.rows)
    n, H, d = Y[0][0].shape
    print(f"layers={len(Y)} rows/head={n} heads={H} dim={d}", flush=True)

    # ---- 1. the variance spectrum, and how much of the allocation _groups already does ----
    spec = []
    for l in sorted(Y):
        for j in (0, 1):
            sig = fitvar[l, j].double().clamp_min(1e-24).sqrt()
            spec.append(dict(layer=l, kind="KV"[j], sig_max=float(sig.max()), sig_min=float(sig.min()),
                             sig_med=float(sig.median()), ratio=float(sig.max() / sig.min()),
                             geo=float(sig.log().mean().exp()), arith=float(sig.mean()),
                             am_gm=float(sig.pow(2).mean() / sig.pow(2).log().mean().exp()),
                             cv2=float(sig.var() / sig.mean().pow(2))))
    mask = {}
    for name, step, j in (("K", a.step_k, 0), ("V", a.step_v, 1)):
        tot = cod = 0
        for l in sorted(Y):
            sig = fitvar[l, j].double().clamp_min(1e-24).sqrt()
            b = (2 * (sig / step).log2()).round().long()
            cod += int((b >= BIN_LO).sum())
            tot += b.numel()
        mask[name] = dict(step=step, coded=cod, total=tot, frac_coded=cod / tot)

    # ---- 2. arm A: uniform step ----
    bitsA = sseA = 0.0
    cgrid = torch.exp(torch.linspace(math.log(0.02), math.log(20.0), 13, dtype=torch.float64))
    Bbits = torch.zeros(len(Y) * 2, len(cgrid))
    Bsse = torch.zeros(len(Y) * 2, len(cgrid))
    steps_c = torch.exp(torch.linspace(math.log(0.15), math.log(8.0), a.grid, dtype=torch.float64))
    nblk = len(Y) * 2
    Hm = torch.zeros(nblk, a.grid + 1, H * d, dtype=torch.float64)
    Dm = torch.zeros(nblk, a.grid + 1, H * d, dtype=torch.float64)
    dropvar = torch.zeros(nblk, H * d, dtype=torch.float64)
    bitsC_target = 0.0

    for bi, l in enumerate(sorted(Y)):
        for j in (0, 1):
            step = a.step_k if j == 0 else a.step_v
            base = 25 * j
            sig = fitvar[l, j].double().clamp_min(1e-24).sqrt()
            y = Y[l][j]
            bA = (2 * (sig / step).log2()).round().long()
            cb = bA >= BIN_LO
            grp = (bA.clamp(BIN_LO, BIN_HI) + 4 + base).expand(n, H, d)
            q = (y / step).round()
            bitsA += group_bits(q[cb.expand(n, H, d)], grp[cb.expand(n, H, d)])
            sseA += float((y - q * step).pow(2).sum())
            # arm B grid: step_i = c * sigma_i, one group (b is constant by construction)
            k = bi * 2 + j
            for ci, c in enumerate(cgrid.tolist()):
                st = (c * sig).clamp_min(1e-9)
                qb = (y / st).round()
                bb = (2 * (sig / st).log2()).round().long()
                cbb = (bb >= BIN_LO).expand(n, H, d)
                sym = qb[cbb].long()
                Bbits[k, ci] = group_bits(sym, torch.zeros_like(sym))
                Bsse[k, ci] = float((y - qb * st).pow(2).sum())
            # arm C: per-column (H, D) curves, with "drop" (H=0, D=var) as grid point 0
            flat = y.reshape(n, H * d)
            dropvar[k] = flat.pow(2).mean(0)
            Hm[k, 0] = 0.0
            Dm[k, 0] = dropvar[k]
            for gi, s in enumerate(steps_c.tolist()):
                qc = (flat / s).round()
                Hm[k, gi + 1] = col_entropy(col_hist(qc, H * d))
                Dm[k, gi + 1] = (flat - qc * s).pow(2).mean(0)
            if os.environ.get("R6A_DEBUG2") and l == 0:
                print(f"   j={j} flat rms={float(flat.pow(2).mean().sqrt()):.4f} "
                      f"H1mean={float(Hm[k,1].mean()):.4f} D0mean={float(Dm[k,0].mean()):.4f} "
                      f"D1mean={float(Dm[k,1].mean()):.4e} cbfrac={float(cb.double().mean()):.3f} "
                      f"bitsA_so_far={bitsA:.3e}", flush=True)
        if l % 9 == 0:
            print(f"  layer {l}: bitsA={bitsA/1e6:.2f}M sseA={sseA:.4e}", flush=True)

    nvals = n * H * d * nblk
    Hm *= n  # per-column entropy -> total bits for that column's n rows
    Dm *= n  # per-column mean squared error -> total squared error
    # ---- 3. pick B's global scale so its bits match A's ----
    tot = Bbits.sum(0)
    order = tot.argsort()
    tot, order = tot[order], order
    bitsA_cap = bitsA
    if bitsA_cap <= tot[0]:
        pick = order[0]
    elif bitsA_cap >= tot[-1]:
        pick = order[-1]
    else:
        hi = int((tot >= bitsA_cap).nonzero()[0])
        i0, i1 = order[hi - 1], order[hi]
        w = (bitsA_cap - Bbits.sum(0)[i0]) / (Bbits.sum(0)[i1] - Bbits.sum(0)[i0])
        bitsB = float(Bbits.sum(0)[i0] + w * (Bbits.sum(0)[i1] - Bbits.sum(0)[i0]))
        sseB = float(Bsse[:, i0].sum() + w * (Bsse[:, i1].sum() - Bsse[:, i0].sum()))
        pick = None
    if pick is not None:
        bitsB, sseB = float(Bbits[:, pick].sum()), float(Bsse[:, pick].sum())

    # ---- 4. C: Lagrangian allocation over the per-column curves ----
    if os.environ.get("R6A_DEBUG"):
        for t in (0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 1e3):
            j = (Dm + t * Hm).argmin(1)
            print(f"   lam={t:g} bits={float(torch.gather(Hm,1,j.unsqueeze(1)).sum()):.4e} "
                  f"target={bitsA:.4e} idx0={(j==0).double().mean():.3f} idxmax={(j==a.grid).double().mean():.3f}",
                  flush=True)
    lo, hi = 1e-9, 1e6
    for _ in range(80):
        lam = math.sqrt(lo * hi)
        idx = (Dm + lam * Hm).argmin(1)
        bits = float(torch.gather(Hm, 1, idx.unsqueeze(1)).sum())
        if bits > bitsA:
            lo = lam
        else:
            hi = lam
    idx = (Dm + lam * Hm).argmin(1)
    bitsC = float(torch.gather(Hm, 1, idx.unsqueeze(1)).sum())
    sseC = float(torch.gather(Dm, 1, idx.unsqueeze(1)).sum())

    out = dict(rows=n, steps=[a.step_k, a.step_v], code_mask=mask,
               spectrum_ratio=[min(s["ratio"] for s in spec), max(s["ratio"] for s in spec)],
               spectrum_cv2=[min(s["cv2"] for s in spec), max(s["cv2"] for s in spec)],
               spectrum_am_gm=[min(s["am_gm"] for s in spec), max(s["am_gm"] for s in spec)],
               spectrum=spec,
               arms={
                   "A_uniform": dict(bits_per_value=bitsA / nvals, mse=sseA / nvals, rmse=math.sqrt(sseA / nvals)),
                   "B_sigma": dict(bits_per_value=bitsB / nvals, mse=sseB / nvals, rmse=math.sqrt(sseB / nvals)),
                   "C_optimal": dict(bits_per_value=bitsC / nvals, mse=sseC / nvals, rmse=math.sqrt(sseC / nvals)),
               })
    out["gain_vs_A"] = {k: 1 - out["arms"][k]["mse"] / out["arms"]["A_uniform"]["mse"] for k in ("B_sigma", "C_optimal")}
    out["rate_ratio_vs_A"] = {k: out["arms"][k]["bits_per_value"] / out["arms"]["A_uniform"]["bits_per_value"]
                              for k in ("B_sigma", "C_optimal")}
    print(json.dumps({k: v for k, v in out.items() if k != "spectrum"}, indent=1))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
