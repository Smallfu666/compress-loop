"""r3c probe: does per-row value energy add anything to attention mass when picking the kept rows?

The codec drops rows outright; decode then attends only to the kept ones.  For the value part of the output, the
error of dropping row j is (roughly) the attention it would have received times its own magnitude, so the row's
importance for a value-side objective is

    D_selector = sum_{j in dropped} mass_j * e_j  /  sum_j mass_j * e_j ,    e_j = ||v_j - mean_v||^2

and the ranking that minimises it is mass^a * e^b with a = b = 1.  Attention-mass-only selection is b = 0.
This probe measures, on public generic KV only:

  1. how flat e_j is inside a (layer, head)  -- if it is flat, mixing cannot reorder anything;
  2. the correlation between mass_j and e_j   -- the brief's drop-if (> 0.8 means the same thing twice);
  3. D at the codec's real body-keep fraction for pure attention, pure energy, kvzap, and a sweep of (a, b);
  4. a control with e_j permuted inside each (layer, head), which keeps both marginals and destroys only the
     pairing: whatever survives there is a marginal effect, whatever dies is a joint effect.

mass comes from ds-r1a's out/attn_kvzap_4k.pt (36 x 8 x 4096, attention actually received, mean over all 4096
queries, sum over the 4 query heads of a kv head -> sums to 4).  CAVEAT, recorded rather than hidden: that prefill
read repo markdown, while captured/generic4k.pt is WikiText, so the (mass, energy) pairing is across two texts of
the same length.  Both marginals are right; the joint is the thing measured under that mismatch, and a mismatch can
only *weaken* a correlation, so the drop-if is conservative and the (3)/(4) numbers are the ones to trust.

Usage, from kvhack/:
  ../.venv/bin/python notes/r3c_probe.py --kv $KV/generic4k.pt --attn ../../ds-r1a/kvhack/out/attn_kvzap_4k.pt \
      --out notes/r3c_probe.json
"""
import argparse
import json
import math
import os

import torch

SINK, TAIL = 4, 128
BODY_KEEP = 0.0916  # keep .12 overall: 3928 rows/layer, 1024 of them the forced tail, over 8 x 3964 body rows


def body_energy(x):
    """x [heads, n, dim] bf16 -> e [heads, nbody] float64, centred the way v10 centres (mean over rows >= sink)."""
    heads, n, dim = x.shape
    f = x.float()
    mu = f[:, SINK:].mean(1, keepdim=True)
    body = f[:, SINK:n - TAIL] - mu
    return body.pow(2).sum(-1).double()


def quantiles(x, qs):
    x = x.flatten().sort().values
    return [float(x[min(int(q * x.numel()), x.numel() - 1)]) for q in qs]


def spearman(a, b):
    ra = a.argsort().argsort().double()
    rb = b.argsort().argsort().double()
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra * rb).sum() / (ra.pow(2).sum().sqrt() * rb.pow(2).sum().sqrt()).clamp_min(1e-30))


def pearson(a, b):
    a, b = a.double(), b.double()
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.pow(2).sum().sqrt() * b.pow(2).sum().sqrt()).clamp_min(1e-30))


def topk(x, k):
    m = torch.zeros(x.numel(), dtype=torch.bool)
    m[x.argsort(descending=True)[:k]] = True
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", required=True)
    ap.add_argument("--attn", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--perm-seeds", type=int, default=8)
    a = ap.parse_args()

    attn = torch.load(a.attn, map_location="cpu", weights_only=False)
    mass_all = attn["mass"].double()  # [L, H, n]
    kvzap_all = attn["kvzap"].double()
    kv = torch.load(a.kv, map_location="cpu", weights_only=False)
    L = len(kv["layers"])
    n = kv["context_length"]
    assert mass_all.shape == (L, 8, n), (mass_all.shape, L, n)
    nbody = n - SINK - TAIL
    body = slice(SINK, n - TAIL)
    res = {"kv": a.kv, "attn": a.attn, "attn_meta": attn["meta"], "n": n, "nbody": nbody, "body_keep": BODY_KEEP,
           "body_keep_rows_per_layer": int(round(BODY_KEEP * 8 * nbody))}

    EV, EK = [], []
    for l in range(L):
        K, V = kv["layers"][l]
        EV.append(body_energy(V[0]))
        EK.append(body_energy(K[0]))
    EV, EK = torch.stack(EV), torch.stack(EK)  # [L, H, nbody]
    mass = mass_all[:, :, body].contiguous()
    kvzap = kvzap_all[:, :, body].contiguous()

    # 1. flatness of the per-row energy inside a (layer, head)
    flat = {}
    for name, E in (("V", EV), ("K", EK)):
        med = E.median(-1, keepdim=True).values.clamp_min(1e-30)
        rel = (E / med).flatten()
        k = int(round(BODY_KEEP * nbody))
        share = torch.stack([E[l, h][topk(E[l, h], k)].sum() / E[l, h].sum() for l in range(L) for h in range(8)])
        flat[name] = dict(
            cv=float((E.std(-1) / E.mean(-1).clamp_min(1e-30)).median()),
            cv_p10=float((E.std(-1) / E.mean(-1).clamp_min(1e-30)).quantile(0.1)),
            cv_p90=float((E.std(-1) / E.mean(-1).clamp_min(1e-30)).quantile(0.9)),
            e_over_median_quantiles={str(q): v for q, v in zip((0.05, 0.25, 0.5, 0.75, 0.95), quantiles(rel, (0.05, 0.25, 0.5, 0.75, 0.95)))},
            top_body_keep_energy_share=float(share.mean()),
            top_body_keep_energy_share_p10=float(share.quantile(0.1)),
            top_body_keep_energy_share_p90=float(share.quantile(0.9)),
        )
    res["energy_flatness"] = flat

    # 2. correlation between the attention a row gets and its value energy
    corr = {}
    for name, E in (("V", EV), ("K", EK)):
        pe, sp = [], []
        for l in range(L):
            for h in range(8):
                m, e = mass[l, h], E[l, h]
                pe.append(pearson(m.log(), e.log()))
                sp.append(spearman(m, e))
        pe_t, sp_t = torch.tensor(pe), torch.tensor(sp)
        pooled = pearson(mass.flatten().log(), E.flatten().log())
        corr[name] = dict(
            pooled_pearson_log=float(pooled),
            pooled_spearman=spearman(mass.flatten(), E.flatten()),
            per_cell_pearson_log_median=float(pe_t.median()),
            per_cell_pearson_log_p10=float(pe_t.quantile(0.1)),
            per_cell_pearson_log_p90=float(pe_t.quantile(0.9)),
            per_cell_spearman_median=float(sp_t.median()),
            per_cell_spearman_p10=float(sp_t.quantile(0.1)),
            per_cell_spearman_p90=float(sp_t.quantile(0.9)),
        )
    res["correlation"] = corr

    # 3. distortion of the value-side objective at the codec's body keep fraction
    k = int(round(BODY_KEEP * nbody))
    base = (mass * EV).sum()

    def D(score, e=EV, m=mass):
        kept = torch.zeros_like(score, dtype=torch.bool)
        for l in range(L):
            for h in range(8):
                kept[l, h] = topk(score[l, h], k)
        return float((m * e).masked_fill(kept, 0).sum() / base), float(m.masked_fill(kept, 0).sum() / m.sum())

    res["distortion"] = {}
    d, dk = D(mass)
    res["distortion"]["attn"] = dict(D=d, mass_dropped=dk)
    d, dk = D(EV)
    res["distortion"]["energy"] = dict(D=d, mass_dropped=dk)
    d, dk = D(kvzap)
    res["distortion"]["kvzap"] = dict(D=d, mass_dropped=dk)
    d, dk = D(torch.rand_like(mass))
    res["distortion"]["random"] = dict(D=d, mass_dropped=dk)
    # the same for the K side (its own objective, reported separately: K damage is a logit perturbation)
    basek = (mass * EK).sum()

    def DK(score):
        kept = torch.zeros_like(score, dtype=torch.bool)
        for l in range(L):
            for h in range(8):
                kept[l, h] = topk(score[l, h], k)
        return float((mass * EK).masked_fill(kept, 0).sum() / basek)
    res["distortion_k"] = {"attn": DK(mass), "energy": DK(EK), "kvzap": DK(kvzap),
                           "random": DK(torch.rand_like(mass))}

    sweep = {}
    for al in (1.0, 0.75, 0.5, 0.25):
        for be in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
            d, dk = D(mass.pow(al) * EV.pow(be))
            sweep[f"a{al}_b{be}"] = dict(D=d, mass_dropped=dk)
    res["sweep"] = sweep

    # 4. control: permute the energy inside each (layer, head) so only the marginals survive
    ctrl = {}
    for seed in range(a.perm_seeds):
        g = torch.Generator().manual_seed(seed)
        P = torch.stack([torch.stack([EV[l, h][torch.randperm(nbody, generator=g)] for h in range(8)]) for l in range(L)])
        row = {}
        for al, be in ((1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)):
            row[f"a{al}_b{be}"] = D(mass.pow(al) * P.pow(be))[0]
        ctrl[seed] = row
    keys = next(iter(ctrl.values())).keys()
    res["permuted_control"] = {key: dict(mean=float(sum(c[key] for c in ctrl.values()) / len(ctrl)),
                                         p10=float(torch.tensor([c[key] for c in ctrl.values()]).quantile(0.1)),
                                         p90=float(torch.tensor([c[key] for c in ctrl.values()]).quantile(0.9)))
                               for key in keys}

    # the brief's premise, tested directly: high-mass rows with almost no energy
    km = int(round(BODY_KEEP * nbody))
    hi = torch.zeros_like(mass, dtype=torch.bool)
    for l in range(L):
        for h in range(8):
            hi[l, h] = topk(mass[l, h], km)
    rel = EV / EV.median(-1, keepdim=True).values.clamp_min(1e-30)
    res["premise"] = dict(
        mean_energy_ratio_of_attn_top=float(rel.masked_select(hi).mean()),
        p10_energy_ratio_of_attn_top=float(rel.masked_select(hi).quantile(0.1)),
        share_of_attn_top_rows_below_half_median_energy=float((rel.masked_select(hi) < 0.5).double().mean()),
        mean_energy_ratio_of_energy_top=float(rel.masked_select(rel > rel.quantile(1 - BODY_KEEP)).mean()),
    )

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("energy_flatness", "correlation", "distortion", "distortion_k",
                                          "premise", "permuted_control")}, indent=1))
    print("sweep (D relative to the mass-only ranking, 1.0 = no change):")
    for key, v in sweep.items():
        print(f"  {key:12s} D={v['D']:.4f}  mass_dropped={v['mass_dropped']:.4f}")
    print("wrote", a.out)


if __name__ == "__main__" and "--calibrate" not in os.sys.argv:
    main()


def calibrate(argv=None):
    """Second stage: energy removed at the codec's two measured keeps, and the P-equivalent of mixing.

    The controller measured, on dev3 s16 (26 items, identical items), P = 98.25 at keep .20 and P = 83.62 at
    keep .12 with KVzap selection (controller/history.json ds-m1).  That fixes the price of one unit of removed
    energy, so any selector's removed energy can be converted to P-equivalent on the same slice.  Assumption stated
    in the note: the P-versus-removed-energy curve is linear between those two points and the same for every
    selector.  Both are approximations; the number is a ceiling, not a measurement.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", required=True)
    ap.add_argument("--attn", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    attn = torch.load(a.attn, map_location="cpu", weights_only=False)
    kv = torch.load(a.kv, map_location="cpu", weights_only=False)
    L, n = len(kv["layers"]), kv["context_length"]
    nbody = n - SINK - TAIL
    mass = attn["mass"].double()[:, :, SINK:n - TAIL].contiguous()
    kvzap = attn["kvzap"].double()[:, :, SINK:n - TAIL].contiguous()
    EV, EK = [], []
    for l in range(L):
        K, V = kv["layers"][l]
        EV.append(body_energy(V[0]))
        EK.append(body_energy(K[0]))
    EV, EK = torch.stack(EV), torch.stack(EK)
    # keep .f -> body rows kept per layer = round(f * 8 * n) - 8 * TAIL, i.e. the forced tail is paid first
    KS = ((0.20, "0.20"), (0.15, "0.15"), (0.12, "0.12"), (0.10, "0.10"))
    keeps = {lab: max(1, (int(round(f * 8 * n)) - 8 * TAIL) // 8) for f, lab in KS}
    sel = {"kvzap": kvzap, "attn": mass, "mix": mass * EV, "energy": EV}
    out = {"keeps": {k: v * 8 for k, v in keeps.items()}, "rows": {}}
    for f, k in keeps.items():
        row = {}
        for name, sc in sel.items():
            kept = torch.zeros_like(sc, dtype=torch.bool)
            for l in range(L):
                for h in range(8):
                    kept[l, h] = topk(sc[l, h], k)
            drop = ~kept
            row[name] = dict(
                U_v=float(EV.masked_select(drop).sum() / EV.sum()),
                U_k=float(EK.masked_select(drop).sum() / EK.sum()),
                W_v=float((mass * EV).masked_select(drop).sum() / (mass * EV).sum()),
                mass_dropped=float(mass.masked_select(drop).sum() / mass.sum()),
                rows_per_layer=int(k),
            )
            row[name]["U_kv"] = (row[name]["U_v"] + row[name]["U_k"]) / 2
        out["rows"][str(f)] = row
    slope = {}
    for metric in ("U_v", "U_kv", "W_v"):
        d = out["rows"]["0.12"]["kvzap"][metric] - out["rows"]["0.20"]["kvzap"][metric]
        slope[metric] = 14.63 / d
    out["p_per_unit"] = slope
    gain = {}
    for f in ("0.20", "0.15", "0.12", "0.10"):
        r = out["rows"][f]
        gain[f] = {f"{name}_minus_attn_p": round(slope[m] * (r["attn"][m] - r[name][m]), 2)
                   for name in ("mix", "kvzap", "energy") for m in ("U_v",)}
        gain[f].update({f"{name}_minus_attn_p_kv": round(slope["U_kv"] * (r["attn"]["U_kv"] - r[name]["U_kv"]), 2)
                        for name in ("mix", "kvzap", "energy")})
        gain[f]["attn_minus_kvzap_p"] = round(slope["U_v"] * (r["kvzap"]["U_v"] - r["attn"]["U_v"]), 2)
    out["p_equivalent_vs_attn"] = gain
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__" and "--calibrate" in os.sys.argv:
    calibrate([x for x in os.sys.argv[1:] if x != "--calibrate"])
