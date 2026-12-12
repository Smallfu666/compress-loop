"""ds-r4b CPU probe: is the KVzap cross-head budget good while its intra-head order is weak?

Replicates v10/v13 `_select` exactly (unit=head, SINK=4, TAIL=128 forced, one global top-m over the body)
and compares three row sets at a fixed keep:

  kvzap   body ranked by the KVzap score (the control, shipped v10/v13 behaviour)
  mass    body ranked by the prefill attention mass (r3b's arm; P 16.16 at keep .10)
  hybrid  the *cell budget* of kvzap, the *within-cell order* of mass

Reads out/attn_kvzap_16k.pt (36 x 8 x 16384 kvzap scores and the same shape of prefill mass; mass sums to
4.0 per cell by construction, hq/hk=4).  Nothing here touches validation/test data.

  python tools/ds_r4b_cpu.py --tensor /path/attn_kvzap_16k.pt --keep 0.10 0.12
"""
import argparse
import json

import torch

SINK = 4
TAIL = 128


def select_global(S, keep):
    """v10 `_select` verbatim: [L,H,n] scores -> bool mask over the body (n-SINK rows)."""
    L, H, n = S.shape
    nsink, nbody = min(SINK, n), max(n - SINK, 0)
    ntail = min(TAIL, nbody)
    body = S[:, :, nsink:].clone()
    body[:, :, nbody - ntail:] = float("inf")
    flat = body.reshape(-1)
    m = min(flat.numel(), max(int(round(keep * flat.numel())), L * H * ntail))
    keepmask = torch.zeros(flat.numel(), dtype=torch.bool)
    keepmask[flat.argsort(descending=True)[:m]] = True
    return keepmask.view(L, H, nbody), nsink, nbody, ntail


def reselect_within_cell(budget_mask, order_S, ntail):
    """Keep each cell's count, take that cell's top rows by order_S; the forced tail stays.

    order_S is [L,H,n] over absolute positions, so the body slice is order_S[:,:,SINK:n-ntail]; using
    order_S[:,:,:nbody-ntail] instead is off by SINK and silently selects the sink rows as body rows.
    """
    L, H, nbody = budget_mask.shape
    out = torch.zeros_like(budget_mask)
    out[:, :, nbody - ntail:] = True
    for l in range(L):
        for h in range(H):
            m = int(budget_mask[l, h].sum())
            free = m - ntail
            if free <= 0:
                continue
            body = order_S[l, h, SINK:order_S.shape[-1] - ntail]
            idx = body.argsort(descending=True)[:free]
            out[l, h, idx] = True
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tensor", default="out/attn_kvzap_16k.pt")
    ap.add_argument("--keep", type=float, nargs="+", default=[0.10, 0.12])
    ap.add_argument("--out", default="out/ds_r4b_cpu.json")
    a = ap.parse_args()

    d = torch.load(a.tensor, map_location="cpu", weights_only=False)
    kv, mass = d["kvzap"].float(), d["mass"].float()
    L, H, n = kv.shape
    nbody = n - SINK
    fair = None
    res = {"tensor": a.tensor, "shape": [L, H, n], "sink": SINK, "tail": TAIL, "keep": {}}

    # --- structural facts that decide the whole axis ------------------------------------------------
    cell_mass = mass.sum(-1)
    res["cell_mass_sum"] = {"mean": float(cell_mass.mean()), "min": float(cell_mass.min()),
                            "max": float(cell_mass.max()),
                            "note": "hq/hk=4 by construction, so mass has no cross-cell information at all"}
    pos_share = (mass[..., :SINK].sum(-1) / cell_mass).mean()
    res["mass_position_share"] = {
        "sink4": float(pos_share),
        "last128": float((mass[..., -128:].sum(-1) / cell_mass).mean()),
        "last1024": float((mass[..., -1024:].sum(-1) / cell_mass).mean()),
        "first1024": float((mass[..., :1024].sum(-1) / cell_mass).mean()),
    }
    # within-cell Spearman(mass, position prior), prior = the across-cell mean mass at each position
    prior = mass.mean(dim=(0, 1))
    def rank(x):
        r = torch.empty_like(x)
        r.scatter_(0, x.argsort().argsort(), torch.arange(x.numel(), dtype=x.dtype))
        return r
    sp_pos = []
    for l in range(L):
        for h in range(H):
            sp_pos.append(torch.corrcoef(torch.stack([rank(mass[l, h]), rank(prior)]))[0, 1])
    res["within_cell_spearman_mass_vs_position"] = {"mean": float(torch.stack(sp_pos).mean()),
                                                    "min": float(torch.stack(sp_pos).min()),
                                                    "max": float(torch.stack(sp_pos).max())}
    # within-cell Spearman(kvzap, mass) — the r2a number, recomputed on this tensor as a sanity check
    sp_kv = []
    for l in range(L):
        for h in range(H):
            sp_kv.append(torch.corrcoef(torch.stack([rank(kv[l, h]), rank(mass[l, h])]))[0, 1])
    res["within_cell_spearman_kvzap_vs_mass"] = {"mean": float(torch.stack(sp_kv).mean()),
                                                 "median": float(torch.stack(sp_kv).median()),
                                                 "min": float(torch.stack(sp_kv).min()),
                                                 "max": float(torch.stack(sp_kv).max())}

    for keep in a.keep:
        fair = keep * nbody
        masks = {}
        masks["kvzap"], nsink, nbody_, ntail = select_global(kv, keep)
        masks["mass"], *_ = select_global(mass, keep)
        masks["hybrid"] = reselect_within_cell(masks["kvzap"], mass, ntail)
        # de-recencyed mass: within-cell percentile of mass minus the position prior's percentile
        rank_prior = rank(prior)
        derec = mass.clone()
        for l in range(L):
            for h in range(H):
                r = rank(mass[l, h])
                derec[l, h] = (r - rank_prior)  # position-adjusted excess
        masks["hybrid_derecency"] = reselect_within_cell(masks["kvzap"], derec, ntail)
        masks["massbudget_kvzaporder"] = reselect_within_cell(masks["mass"], kv, ntail)

        tot_mass = float(cell_mass.sum())
        block = {"fair_per_cell": fair, "cells": {}, "selection": {}}
        for name, mk in masks.items():
            cnt = mk.sum(-1)  # [L,H] body rows kept
            cells = cnt.reshape(-1)
            kept_mass = float((mass[:, :, nsink:][mk]).sum()) + float(mass[:, :, :nsink].sum())
            block["cells"][name] = {
                "below_half_fair": int((cells < 0.5 * fair).sum()),
                "below_quarter_fair": int((cells < 0.25 * fair).sum()),
                "max_over_fair": float(cells.max() / fair),
                "gini_like": float((cells / cells.sum()).pow(2).sum() * cells.numel()),
                "min_rows": int(cells.min()),
            }
            dropped = 1.0 - kept_mass / tot_mass
            block["selection"][name] = {
                "kept_frac": float(mk.sum().item() + nsink * L * H) / float(L * H * n),
                "mass_kept": kept_mass / tot_mass,
                "dropped_mass": dropped,
            }
        base = block["selection"]["kvzap"]["dropped_mass"]
        for name in block["selection"]:
            dm = block["selection"][name]["dropped_mass"]
            block["selection"][name]["dropped_mass_rel_vs_kvzap"] = dm / base
        # overlap of each set with the control
        km = masks["kvzap"]
        for name, mk in masks.items():
            inter = float((mk & km).sum())
            union = float((mk | km).sum())
            block["selection"][name]["jaccard_vs_kvzap"] = inter / union
            block["selection"][name]["share_of_kvzap_rows_kept"] = inter / float(km.sum())
        # where the kept rows sit in the sequence (body only, tail excluded so it cannot flatter)
        bodyonly = slice(nsink, n - TAIL)
        pos = torch.arange(nbody, dtype=torch.float32)[bodyonly]
        for name, mk in masks.items():
            m = mk[:, :, bodyonly]
            w = m.float().sum()
            block["selection"][name]["mean_body_position"] = float((m.float() * pos).sum() / w) / float(nbody)
            block["selection"][name]["share_first25pct"] = float(m[:, :, : nbody // 4].sum() / w)
            block["selection"][name]["share_last25pct"] = float(m[:, :, -nbody // 4:].sum() / w)
        res["keep"][f"{keep:.2f}"] = block

    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
