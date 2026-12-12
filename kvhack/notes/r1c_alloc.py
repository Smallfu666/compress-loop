"""ds-r1c: turn per-layer sensitivity + measured per-layer price into a 36-dim keep vector.

Model, all terms measured rather than assumed:

  price  C_l  = ncol_K(l) + ncol_V(l)      coded coefficients per kept row (notes/r1c_layers.json)
  drop   f_l(p)                            fraction of the layer's KV energy a keep p removes (same file)
  loss   KL_l(p) ~= s_l * f_l(p)           s_l = measured KL per unit relative KV error (tools/sens.py)

so the allocation minimises sum_l s_l f_l(p_l) subject to sum_l C_l p_l = budget.  The Lagrangian is linear in p
around the operating point, so the optimum is bang-bang on r_l = s_l / C_l: give the layers with the largest loss
per byte p_max, the rest p_min, and interpolate one layer to land exactly on the budget.

    python notes/r1c_alloc.py --sens out/sens_r1c.pt --layers notes/r1c_layers.json --target-keep 0.10
"""
import argparse
import json
import math
from pathlib import Path

import torch


def frac_curve(row, keeps):
    """f_l(p) from the measured dropped_frac entries, linearly interpolated in p."""
    xs = sorted(float(k) for k in row["dropped_frac"])
    ys = [row["dropped_frac"][f"{x:g}"] for x in xs]

    def f(p):
        if p <= xs[0]:
            return ys[0]
        if p >= xs[-1]:
            return ys[-1]
        for i in range(len(xs) - 1):
            if xs[i] <= p <= xs[i + 1]:
                t = (p - xs[i]) / (xs[i + 1] - xs[i])
                return ys[i] * (1 - t) + ys[i + 1] * t
        raise AssertionError
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sens", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--target-keep", type=float, default=0.10)
    ap.add_argument("--pmin", type=float, default=0.02)
    ap.add_argument("--pmax", type=float, default=0.30)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    s = torch.load(a.sens, map_location="cpu", weights_only=True)["sens"].double()   # [layers, 2] K,V
    rows = json.loads(Path(a.layers).read_text())["layers"]
    L = len(rows)
    C = torch.tensor([r["K"]["ncol_fit"] + r["V"]["ncol_fit"] for r in rows], dtype=torch.float64)
    sens = s.sum(1)                                                                  # both tensors of the layer
    r = sens / C
    order = torch.argsort(r, descending=True)

    # price-weighted average keep must equal target_keep * mean(C): the same total bytes a flat keep would spend
    budget = a.target_keep * C.sum()
    keep = torch.full((L,), a.pmin, dtype=torch.float64)
    spent = a.pmin * C.sum()
    for l in order.tolist():
        add = (a.pmax - a.pmin) * float(C[l])
        if spent + add <= budget:
            keep[l] = a.pmax
            spent += add
        else:
            room = (budget - spent) / float(C[l])
            keep[l] = a.pmin + max(0.0, min(a.pmax - a.pmin, room))
            spent = budget
            break
    # One drop curve per layer: K and V rows leave together, so average their measured curves.
    f = [(lambda a, b: (lambda p: 0.5 * (a(p) + b(p))))(
             frac_curve(r_["K"], sorted(float(k) for k in r_["K"]["dropped_frac"])),
             frac_curve(r_["V"], sorted(float(k) for k in r_["V"]["dropped_frac"]))) for r_ in rows]
    loss = sum(float(sens[l]) * f[l](float(keep[l])) for l in range(L))
    flat = a.target_keep
    loss_flat = sum(float(sens[l]) * f[l](flat) for l in range(L))
    avg = float((keep * C).sum() / C.sum())
    ratio = 62.49 * (0.20 / avg) if avg else float("nan")
    ranked = order.tolist()
    print(f"target_keep {a.target_keep:.3f}  price-weighted avg keep {avg:.4f}  predicted ratio {ratio:.1f}x")
    print(f"modelled KL  flat {loss_flat:.4g}  allocated {loss:.4g}  reduction {100 * (1 - loss / loss_flat):.1f}%")
    print("starve (lowest loss per byte): " + " ".join(f"L{l}({float(r[l]):.2g})" for l in ranked[-6:][::-1]))
    print("protect (highest loss per byte): " + " ".join(f"L{l}({float(r[l]):.2g})" for l in ranked[:6]))
    print("keep vector: " + ",".join(f"{float(v):.4f}" for v in keep))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(
            keep=[float(v) for v in keep], avg_keep=avg, predicted_ratio=ratio, target_keep=a.target_keep,
            pmin=a.pmin, pmax=a.pmax, rank=ranked, sens=[float(v) for v in sens], price=[float(v) for v in C],
            modelled_kl_flat=loss_flat, modelled_kl_alloc=loss)))


if __name__ == "__main__":
    main()
