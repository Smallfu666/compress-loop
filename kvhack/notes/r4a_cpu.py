"""r4a CPU gate: does a free (no-query) concentration signal predict how much keep a unit needs?

Data: out/attn_kvzap_16k.pt and out/attn_kvzap_4k.pt  ({kvzap, mass} [36,8,n], one generic prose context each).
Nothing here reads eval data. mass is the attention mass of 1024 strided queries of the same context.

Units are *pseudo-items*: a token span of one context, pooled over all 288 (layer, head) cells and ranked by
KVzap exactly like v10's global head-unit top-KEEP. That reproduces the real selector's geometry, so "keep needed
by this unit" is the same quantity the codec spends.

Target  k*_i = min keep such that unit i's pooled KVzap ranking covers C_target of unit i's own mass,
               C_target = median coverage at keep .12 (equalisation target: nobody is worse than the median now).
Feature  free signals from the KVzap score distribution alone (what compress() already has) + length.

Gate (from the brief): Spearman(feature, k*) < 0.3 for every free feature -> the axis needs another feature.
"""
import json
import math
import sys

import torch

SINK, TAIL = 4, 128
GRID = [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.40, 0.60, 1.0]


def rank(a):
    o = a.argsort()
    r = torch.empty(a.numel(), dtype=torch.float64)
    r[o] = torch.arange(a.numel(), dtype=torch.float64)
    return r


def spearman(x, y):
    x, y = torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    rx, ry = rank(x) - (x.numel() - 1) / 2, rank(y) - (y.numel() - 1) / 2
    d = (rx * rx).sum().sqrt() * (ry * ry).sum().sqrt()
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def pearson(x, y):
    x, y = torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    x, y = x - x.mean(), y - y.mean()
    d = (x * x).sum().sqrt() * (y * y).sum().sqrt()
    return float((x * y).sum() / d) if d > 0 else float("nan")


def coverage_curve(s, a, grid=GRID):
    """Mass fraction of `a` captured by the top-f of `s`, for every f in grid."""
    order = s.argsort(descending=True)
    csum = a[order].cumsum(0) / a.sum()
    n = s.numel()
    return [float(csum[min(n - 1, max(0, int(round(f * n)) - 1))]) for f in grid]


def features(s, n_total):
    """Signals compress() can compute with no query and no mass: the KVzap score distribution's shape."""
    x = s.double()
    mu, sd = x.mean(), x.std()
    p = torch.softmax(x, 0)  # scores are ~log-scores, so softmax(s) is the scorer's own implied distribution
    k1 = max(1, int(round(0.01 * x.numel())))
    top = p.topk(k1).values.sum()
    # how many slots are within one score-unit of the best slot (a "many near-ties" count)
    near = (x >= x.max() - 1.0).double().mean()
    z = (x - mu) / sd.clamp_min(1e-9)
    return dict(
        f_softmax_top1pct=float(top),
        f_entropy=float(-(p * p.clamp_min(1e-30).log()).sum()),
        f_near1=float(near),
        f_std=float(sd),
        f_range=float(x.max() - x.min()),
        f_skew=float((z ** 3).mean()),
        f_top_frac_above_mean=float((x > mu).double().mean()),
    )


def mass_features(a):
    """Diagnostics that DO need attention mass (only available if compress() recomputes q,k mass)."""
    x = a.double()
    p = x / x.sum()
    k1 = max(1, int(round(0.01 * x.numel())))
    return dict(
        g_mass_top1pct=float(p.topk(k1).values.sum()),
        g_mass_entropy=float(-(p * p.clamp_min(1e-30).log()).sum()),
        g_mass_gini=float((2 * torch.arange(1, x.numel() + 1, dtype=torch.float64) * p.sort().values).sum()
                          / x.numel() - (x.numel() + 1) / x.numel()),
    )


def units(d, span):
    """Pool (kvzap, mass) over all 288 cells inside each token span -> one pseudo-item per span."""
    s, a = d["kvzap"], d["mass"]
    L, H, n = s.shape
    body_s = s[:, :, SINK:n - TAIL].reshape(-1, n - SINK - TAIL)
    body_a = a[:, :, SINK:n - TAIL].reshape(-1, n - SINK - TAIL)
    nb = body_s.shape[1]
    out = []
    for t0 in range(0, nb - span + 1, span):
        ss = body_s[:, t0:t0 + span].reshape(-1)
        aa = body_a[:, t0:t0 + span].reshape(-1)
        if float(aa.sum()) <= 0:
            continue
        out.append((t0, ss, aa))
    return out


def cells(d):
    s, a = d["kvzap"], d["mass"]
    L, H, n = s.shape
    for l in range(L):
        for h in range(H):
            yield (l, h), s[l, h, SINK:n - TAIL].clone(), a[l, h, SINK:n - TAIL].clone()


def run(path, tag):
    d = torch.load(path, map_location="cpu", weights_only=False)
    res = {"path": path, "tag": tag, "shape": list(d["kvzap"].shape)}

    # --- cell level: 288 samples per context, the finest granularity the data has
    rows = []
    for (l, h), s, a in cells(d):
        cov = coverage_curve(s, a)
        f = features(s, s.numel())
        g = mass_features(a)
        rows.append(dict(l=l, h=h, cov=cov, **f, **g))
    res["cells"] = len(rows)
    res["cell_corr"] = {}
    cov12 = torch.tensor([r["cov"][GRID.index(0.12)] for r in rows])
    for key in [k for k in rows[0] if k not in ("l", "h", "cov")]:
        v = torch.tensor([r[key] for r in rows])
        res["cell_corr"][key] = dict(spearman=spearman(v, cov12), pearson=pearson(v, cov12))
    res["cell_cov12_quantiles"] = [float(q) for q in cov12.quantile(torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0]))]

    # --- pseudo-item level (the geometry the codec actually spends in)
    res["span"] = {}
    for span in (512, 1024, 2048, 4096):
        us = units(d, span)
        if len(us) < 4:
            continue
        rows = []
        for t0, s, a in us:
            cov = coverage_curve(s, a)
            rows.append(dict(t0=t0, cov=cov, **features(s, s.numel()), **mass_features(a)))
        c12 = torch.tensor([r["cov"][GRID.index(0.12)] for r in rows])
        target = float(c12.median())
        # oracle keep: the least keep that brings this unit to the equalisation target
        kstar = []
        for r in rows:
            k = 1.0
            for f, c in zip(GRID, r["cov"]):
                if c >= target:
                    k = f
                    break
            kstar.append(k)
        kstar_t = torch.tensor(kstar)
        entry = dict(n_units=len(rows), target_cov12=target,
                     cov12=[float(x) for x in c12],
                     kstar=[float(x) for x in kstar],
                     kstar_mean=float(kstar_t.mean()), kstar_p90=float(kstar_t.quantile(0.9)),
                     kstar_max=float(kstar_t.max()),
                     kstar_min=float(kstar_t.min()),
                     cost_vs_fixed=float(kstar_t.mean() / 0.12),
                     fixed_needed_for_worst=float(kstar_t.max() / 0.12),
                     corr={})
        for key in [k for k in rows[0] if k not in ("t0", "cov")]:
            v = torch.tensor([r[key] for r in rows], dtype=torch.float64)
            entry["corr"][key] = dict(spearman=spearman(v, kstar_t), pearson=pearson(v, kstar_t),
                                      spearman_vs_cov12=spearman(v, c12))
        res["span"][str(span)] = entry
    return res


def main():
    out = {}
    for path, tag in (("kvhack/out/attn_kvzap_16k.pt", "16k"), ("kvhack/out/attn_kvzap_4k.pt", "4k")):
        out[tag] = run(path, tag)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
