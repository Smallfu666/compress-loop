"""r8a CPU probe: can a zero-bit decoder-side map reconstruct the EVICTED rows?

Premise check first: what does v10 actually do with an evicted row?  decompress() writes a zero into a [heads, n, dim]
buffer and returns a per-head PREFIX mask (`arange(n) < cnt`), which harness.kvh_attention turns into an additive
attention mask.  So an evicted row is not "filled with the head mean" and it is not attended to at all: its slot is
excluded from the softmax and the kept slots are renormalised.  Any reconstruction therefore only matters if the mask
is dropped as well, and then a *wrong* row is worse than no row.  This probe measures both halves:

  recon error   relative L2 on the evicted rows, baseline = the head mean (what "zero" means in the codec's
                centred/scaled space), for four zero-bit estimators.
  value ceiling with the evicted rows' real attention mass (out/attn_kvzap_4k.pt) as the weight:
                  E_mask = sum m_i ||v_i - vbar_kept||^2   (what masking does today)
                  E_cand = sum m_i ||v_i - vhat_i||^2     (best case: reconstructed weights are exact)
                and the reduction 1 - E_cand/E_mask.  This is the axis' ceiling in the metric that reaches the score.

Usage (from the repo root, 2 threads):
  python kvhack/notes/r8a_cpu.py --kv $KV/generic4k.pt --scores kvhack/out/attn_kvzap_4k.pt --keep 0.12
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "solutions"))
from v10 import rope, rope_cos_sin  # the codec's own RoPE, so the spaces match

SINK, TAIL = 4, 128


def select(scores, keep):
    """v10's selector, verbatim in effect: 4 sinks, a forced 128-token tail, one global top-k over the body."""
    L, H, n = scores.shape
    nbody = n - SINK
    total = L * H * nbody
    m = int(round(keep * total))
    sel = torch.zeros(L, H, nbody, dtype=torch.bool)
    sel[:, :, -TAIL:] = True
    free = scores[:, :, SINK:].clone()
    free[:, :, -TAIL:] = -1e30
    nfree = m - L * H * TAIL
    sel.reshape(-1)[free.reshape(-1).argsort(descending=True)[:nfree]] = True
    return sel


def neighbour_pairs(kept):
    """For every evicted index, the kept index before and after it (clamped at the ends)."""
    n = kept.numel()
    idx = torch.arange(n)
    prev = torch.where(kept, idx, torch.full_like(idx, -1)).cummax(0).values
    nxt = torch.where(kept, idx, torch.full_like(idx, n)).flip(0).cummin(0).values.flip(0)
    return prev.clamp_min(0), nxt.clamp_max(n - 1)


def lerp_weights(dropped, prev, nxt):
    span = (nxt - prev).clamp_min(1).float()
    w = ((dropped - prev).float() / span).clamp(0, 1)
    return 1 - w, w


def context(x, kept, d_idx, span=1):
    """The kept neighbours of every evicted row: [n, 2*span*d], nearest first."""
    prev, nxt = neighbour_pairs(kept)
    idx = torch.arange(kept.numel())
    cols = []
    for step in range(1, span + 1):
        pi = torch.where(kept, idx, torch.full_like(idx, -1)).cummax(0).values
        for _ in range(step - 1):
            pi = torch.where((pi > 0) & ~kept[pi], pi - 1, pi)
        ni = torch.where(kept, idx, torch.full_like(idx, kept.numel())).flip(0).cummin(0).values.flip(0)
        for _ in range(step - 1):
            ni = torch.where((ni < kept.numel() - 1) & ~kept[ni], ni + 1, ni)
        cols.append(x[pi[d_idx].clamp_min(0)])
        cols.append(x[ni[d_idx].clamp_max(kept.numel() - 1)])
    del prev, nxt
    return torch.cat(cols, 1)


def fit_map(feats, target, ridge=1e-2):
    """Ridge least squares, feats [n, f] -> target [n, d]."""
    f = feats.shape[1]
    A = feats.T @ feats
    A += ridge * A.diagonal().mean() * torch.eye(f)
    return torch.linalg.solve(A, feats.T @ target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", default=os.environ.get("KV", "") + "/generic4k.pt")
    ap.add_argument("--scores", default="kvhack/out/attn_kvzap_4k.pt")
    ap.add_argument("--keep", type=float, default=0.12)
    ap.add_argument("--ranks", default="2,4,8,16")
    ap.add_argument("--fit-layers", type=int, default=18, help="layers whose evicted rows fit A_h; the rest test it")
    ap.add_argument("--out", default="kvhack/out/r8a_cpu.json")
    a = ap.parse_args()
    torch.set_num_threads(2)
    ranks = [int(r) for r in a.ranks.split(",")]
    t0 = time.time()

    sc = torch.load(a.scores, map_location="cpu", weights_only=False)
    scores, mass = sc["kvzap"].float(), sc["mass"].float()
    L, H, n = scores.shape
    sel = select(scores, a.keep)
    nbody = n - SINK
    mass_b = mass[:, :, SINK:]
    frac = sel.float().mean().item()
    mass_kept = (mass_b[sel].sum() / mass_b.sum()).item()
    print(f"keep={a.keep} kept_frac={frac:.4f} body_mass_kept={mass_kept:.4f} "
          f"sink_mass_share={(mass[:, :, :SINK].sum() / mass.sum()).item():.4f}", flush=True)

    kv = torch.load(a.kv, map_location="cpu", weights_only=False)["layers"]
    cos, sin = rope_cos_sin(n, 128, "cpu")

    # accumulators, per kind: unweighted and mass-weighted numerator/denominator
    def zero():
        return {"num": 0.0, "den": 0.0, "wnum": 0.0, "wden": 0.0, "w": 0.0}
    arms = ["mean", "nn", "lerp"] + [f"pca{r}" for r in ranks] + ["lin2", "lin4"]
    acc = {k: {arm: zero() for arm in arms} for k in ("K", "V")}
    vmix = {arm: {"num": 0.0, "w": 0.0} for arm in ["mean"] + arms[1:]}
    vmix_mask = {"num": 0.0, "w": 0.0}
    # A_h: per head, per kind, per context width, fitted on the first --fit-layers layers
    feats_fit = {(k, w): [[] for _ in range(H)] for k in ("K", "V") for w in (1, 2)}
    targ_fit = {k: [[] for _ in range(H)] for k in ("K", "V")}
    cache = {k: [] for k in ("K", "V")}  # per layer: (x, kept, prev, nxt, mu, s, mass)

    for l in range(L):
        for kind, j in (("K", 0), ("V", 1)):
            raw = kv[l][j][0].float().permute(1, 0, 2)  # [tokens, heads, dim], post-RoPE
            if kind == "K":
                raw = rope(raw, cos, sin, inverse=True)
            body = raw[SINK:]
            mu = body.mean(0)                                  # exactly what the codec stores
            s = (body - mu).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
            x = (body - mu) / s[None, :, None]                 # [nbody, H, d] in the codec's own space
            cache[kind].append((x, mu, s))
            if l >= a.fit_layers:
                continue
            for h in range(H):
                kept = sel[l, h]
                if kept.all() or not kept.any():
                    continue
                d_idx = (~kept).nonzero().squeeze(1)
                for w in (1, 2):
                    feats_fit[kind, w][h].append(context(x[:, h], kept, d_idx, w))
                targ_fit[kind][h].append(x[d_idx, h])
    maps = {}
    for kind in ("K", "V"):
        for h in range(H):
            for w in (1, 2):
                if feats_fit[kind, w][h]:
                    maps[kind, h, w] = fit_map(torch.cat(feats_fit[kind, w][h]), torch.cat(targ_fit[kind][h]))
    print(f"fitted {len(maps)} maps on layers < {a.fit_layers}, {time.time() - t0:.0f}s", flush=True)

    for l in range(L):
        for kind in ("K", "V"):
            x, mu, s = cache[kind][l]
            d = x.shape[-1]
            m = mass_b[l]  # [H, nbody]
            for h in range(H):
                kept = sel[l, h]
                prev, nxt = neighbour_pairs(kept)
                d_idx = (~kept).nonzero().squeeze(1)
                if d_idx.numel() == 0 or kept.sum() < 8:
                    continue
                xd = x[d_idx, h]                                  # [nd, d] ground truth
                mh = m[h][d_idx]                                  # attention mass each evicted row receives
                xp, xn = x[prev[d_idx], h], x[nxt[d_idx], h]
                wp, wn = lerp_weights(d_idx, prev[d_idx], nxt[d_idx])
                w = wp[:, None]
                pred = {"mean": torch.zeros_like(xd),
                        "nn": torch.where(w > .5, xn, xp),
                        "lerp": wp[:, None] * xp + wn[:, None] * xn}
                lr = pred["lerp"]
                kept_rows = x[kept, h]
                U = torch.linalg.svd(kept_rows - kept_rows.mean(0), full_matrices=False).Vh.T  # [d, r_max]
                for r in ranks:
                    Ur = U[:, :r]
                    pred[f"pca{r}"] = (lr @ Ur) @ Ur.T
                for w, name in ((1, "lin2"), (2, "lin4")):
                    if (kind, h, w) in maps:
                        pred[name] = context(x[:, h], kept, d_idx, w) @ maps[kind, h, w]
                den = xd.pow(2).sum().item()
                wden = (mh[:, None] * xd.pow(2)).sum().item()
                for arm in arms:
                    if arm not in pred:
                        continue
                    e = (xd - pred[arm]).pow(2)
                    acc[kind][arm]["num"] += e.sum().item()
                    acc[kind][arm]["den"] += den
                    acc[kind][arm]["wnum"] += (mh[:, None] * e).sum().item()
                    acc[kind][arm]["wden"] += wden
                if kind == "V":
                    # what masking does: the evicted mass is renormalised onto the kept rows, whose
                    # mass-weighted mean value is the best a zero-information fill can be.
                    mk = m[h][kept]
                    vbar = (mk[:, None] * x[kept, h]).sum(0) / mk.sum().clamp_min(1e-9)
                    e_mask = (xd - vbar).pow(2)
                    vmix_mask["num"] += (mh[:, None] * e_mask).sum().item()
                    vmix_mask["w"] += mh.sum().item()
                    for arm in arms:
                        if arm not in pred:
                            continue
                        vmix[arm]["num"] += (mh[:, None] * (xd - pred[arm]).pow(2)).sum().item()
                        vmix[arm]["w"] += mh.sum().item()
    res = {}
    for kind in ("K", "V"):
        res[kind] = {}
        for arm in arms:
            A = acc[kind][arm]
            if A["den"] == 0:
                continue
            res[kind][arm] = dict(rel=(A["num"] / A["den"]) ** .5,
                                  rel_mass=(A["wnum"] / A["wden"]) ** .5)
    vmask = (vmix_mask["num"] / vmix_mask["w"]) ** .5
    vres = {arm: dict(rel_vmix=(v["num"] / v["w"]) ** .5, cut=1 - (v["num"] / v["w"]) / (vmix_mask["num"] / vmix_mask["w"]))
            for arm, v in vmix.items()}
    print(f"\n{'arm':8s} {'K rel':>8s} {'K mass':>8s} {'V rel':>8s} {'V mass':>8s} {'V vmix':>8s} {'cut':>7s}")
    print(f"{'mask':8s} {'':>8s} {'':>8s} {'':>8s} {'':>8s} {vmask:8.4f}")
    for arm in arms:
        if arm not in res["K"]:
            continue
        r = res["K"][arm], res["V"][arm]
        vv = vres.get(arm, {})
        print(f"{arm:8s} {r[0]['rel']:8.4f} {r[0]['rel_mass']:8.4f} {r[1]['rel']:8.4f} {r[1]['rel_mass']:8.4f} "
              f"{vv.get('rel_vmix', float('nan')):8.4f} {100 * vv.get('cut', float('nan')):6.1f}%")
    out = dict(keep=a.keep, kept_frac=frac, body_mass_kept=mass_kept,
               sink_mass_share=(mass[:, :, :SINK].sum() / mass.sum()).item(),
               recon=res, v_mix_mask=vmask, v_mix=vres, fit_layers=a.fit_layers, ranks=ranks,
               kv=a.kv, scores=a.scores, seconds=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {a.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
