"""ds-r6b analysis: the equal-marginal (step_K, step_V) split at fixed total bits, and what it is worth.

Inputs are the two measurement files (dsr6b_kvstep.py for exact bytes + v10's own relative error,
dsr6b_metric.py for the same curves in the codec's normalised coordinates).  K and V are separable in the
codec, so each file's rows give one point of each kind's rate-distortion curve.

Two duals are solved by interpolating each kind's (step -> bits) and (step -> rel) curve in log-log:
  iso-bits : minimise D_k + D_v   s.t. bits_k + bits_v = bits at the shipped (1.6, 1.5)
  iso-D    : minimise bits_k + bits_v  s.t. D_k + D_v = D at the shipped (1.6, 1.5)
and the marginal |dD/dR| of each kind at the shipped point, which is what "equal marginal" is about.

Usage: python3 kvhack/tools/dsr6b_solve.py --codec /tmp/dsr6b/row.json --metric /tmp/dsr6b/metric.json
"""
import argparse
import json
import math

BASE = (1.6, 1.5)


def interp(xs, ys, x):
    """Piecewise linear in log-log; xs ascending, ys monotone. Clamps outside the measured range."""
    lx, ly = [math.log(v) for v in xs], [math.log(v) for v in ys]
    t = math.log(x)
    if t <= lx[0]:
        i = 0
    elif t >= lx[-1]:
        i = len(lx) - 2
    else:
        i = max(j for j in range(len(lx) - 1) if lx[j] <= t)
    w = (t - lx[i]) / (lx[i + 1] - lx[i])
    return math.exp(ly[i] + w * (ly[i + 1] - ly[i]))


def curves(rows, key):
    """{kind: (steps ascending, bits, rel)} from the measurement rows, one point per distinct step."""
    out = {}
    for j, kk in ((0, "K"), (1, "V")):
        pts = {}
        for r in rows:
            st = r["step_k"] if j == 0 else r["step_v"]
            b = r["k_bytes"] if j == 0 else r["v_bytes"]
            d = r["rel_k"] if j == 0 else r["rel_v"]
            pts.setdefault(round(st, 4), (b, d))
        xs = sorted(pts)
        out[kk] = (xs, [pts[x][0] for x in xs], [pts[x][1] for x in xs])
    return out


def solve(cv, weights, total_bits=None, total_d=None):
    """Iso-bits (given total_bits) or iso-D (given total_d). Returns the optimum and the baseline."""
    (kx, kb, kd), (vx, vb, vd) = cv["K"], cv["V"]
    b0 = interp(kx, kb, BASE[0]) + interp(vx, vb, BASE[1])
    d0 = weights[0] * interp(kx, kd, BASE[0]) + weights[1] * interp(vx, vd, BASE[1])
    best = None
    if total_bits is None and total_d is None:
        return dict(baseline_bits=b0, baseline_D=d0, best=None)
    grid = [1.0 + 0.005 * i for i in range(0, 601)]  # step_k 1.00 .. 4.00
    for sk in grid:
        kbits = interp(kx, kb, sk)
        if total_bits is not None:
            want = total_bits - kbits
            if not (min(vb) * 0.9 <= want <= max(vb) * 1.1):
                continue
            sv = interp([b for b in vb], vx, want) if vb == sorted(vb) else _inv(vb, vx, want)
            if not (min(vx) * 0.85 <= sv <= max(vx) * 1.15):
                continue
            D = weights[0] * interp(kx, kd, sk) + weights[1] * interp(vx, vd, sv)
            val = D
        else:
            want = total_d - weights[0] * interp(kx, kd, sk)
            if not (0 < want < weights[1] * max(vd) * 1.1):
                continue
            sv = _inv(vd, vx, want / weights[1])
            if not (min(vx) * 0.85 <= sv <= max(vx) * 1.15):
                continue
            val = kbits + interp(vx, vb, sv)
        if best is None or val < best["val"]:
            best = dict(val=val, step_k=sk, step_v=sv)
    return dict(baseline_bits=b0, baseline_D=d0, best=best)


def _inv(ys, xs, y):
    """step whose rel equals y (ys must be ascending in step)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    ys2 = [ys[i] for i in order]
    xs2 = [xs[i] for i in order]
    return interp(ys2, xs2, y)


def marginal(cv, weights, lo, hi):
    """|dD/dR| per kind over a step interval, bits = bytes*8."""
    (kx, kb, kd), (vx, vb, vd) = cv["K"], cv["V"]
    out = {}
    for j, kk in ((0, "K"), (1, "V")):
        xs = kx if j == 0 else vx
        bs = kb if j == 0 else vb
        ds = kd if j == 0 else vd
        b1, b2 = interp(xs, bs, lo), interp(xs, bs, hi)
        d1, d2 = interp(xs, ds, lo), interp(xs, ds, hi)
        out[kk] = dict(step_lo=lo, step_hi=hi, bits_lo=b1 * 8, bits_hi=b2 * 8,
                       d_lo=d1, d_hi=d2, slope=(d2 - d1) / (b2 * 8 - b1 * 8))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codec", default="/tmp/dsr6b/row.json")
    ap.add_argument("--metric", default="/tmp/dsr6b/metric.json")
    ap.add_argument("--out", default="/tmp/dsr6b/solve.json")
    a = ap.parse_args()
    rows = json.load(open(a.codec))["rows"]
    met = json.load(open(a.metric))["per_step"]

    cv_orig = curves(rows, "rel")
    # normalised-coordinate curves: same bytes, the metric file's rel
    cv_norm, cv_cent = {}, {}
    for mkey, dst in (("rel_norm", cv_norm), ("rel_cent", cv_cent)):
        for j, kk in ((0, "K"), (1, "V")):
            pts = {}
            for r in rows:
                st = r["step_k"] if j == 0 else r["step_v"]
                b = r["k_bytes"] if j == 0 else r["v_bytes"]
                d = met[str(round(st, 4))][kk][mkey]
                pts.setdefault(round(st, 4), (b, d))
            xs = sorted(pts)
            dst[kk] = (xs, [pts[x][0] for x in xs], [pts[x][1] for x in xs])

    W = {"equal": (1.0, 1.0), "sens_r1c": (0.0261, 0.0205)}
    res = {}
    for mname, cv in (("orig_rel_v10log", cv_orig), ("norm_rel_unitvar", cv_norm),
                      ("cent_rel_s2weighted", cv_cent)):
        for wname, w in W.items():
            key = f"{mname}|{wname}"
            sb = solve(cv, w, total_bits=None)  # just the baseline
            tot_bits = sb["baseline_bits"]
            tot_d = sb["baseline_D"]
            r_bits = solve(cv, w, total_bits=tot_bits)
            r_d = solve(cv, w, total_d=tot_d)
            marg = marginal(cv, w, 1.3, 2.0)
            res[key] = dict(
                baseline=dict(bits=tot_bits, D=tot_d, rel_k=interp(cv["K"][0], cv["K"][2], BASE[0]),
                              rel_v=interp(cv["V"][0], cv["V"][2], BASE[1])),
                iso_bits=dict(step_k=r_bits["best"]["step_k"], step_v=r_bits["best"]["step_v"],
                              D=r_bits["best"]["val"], gain=r_bits["best"]["val"] / tot_d - 1),
                iso_D=dict(step_k=r_d["best"]["step_k"], step_v=r_d["best"]["step_v"],
                           bits=r_d["best"]["val"], saving=r_d["best"]["val"] / tot_bits - 1),
                marginal=marg,
                marginal_ratio=abs(marg["V"]["slope"] / marg["K"]["slope"]),
            )
    # what the kept rows' error is worth against the whole cache: (1-keep) + keep*rel
    keep = json.load(open(a.codec))["keep"]
    worth = {}
    for mname, cv in (("orig_rel_v10log", cv_orig), ("norm_rel_unitvar", cv_norm),
                      ("cent_rel_s2weighted", cv_cent)):
        rk = interp(cv["K"][0], cv["K"][2], BASE[0])
        rv = interp(cv["V"][0], cv["V"][2], BASE[1])
        tot = (1 - keep) + keep * rk + (1 - keep) + keep * rv
        g = abs(res[f"{mname}|equal"]["iso_bits"]["gain"])
        worth[mname] = dict(rel_kept=dict(K=rk, V=rv), total_distortion=tot,
                            kept_share_of_total=keep * (rk + rv) / tot,
                            best_gain_on_kept=g,
                            gain_on_total=g * keep * (rk + rv) / tot,
                            P_at_16_7=g * keep * (rk + rv) / tot * 16.7,
                            P_at_33_6=g * keep * (rk + rv) / tot * 33.6)
    out = dict(base_steps=BASE, keep=keep, results=res, worth=worth,
               curves_orig={k: dict(steps=v[0], bytes=v[1], rel=v[2]) for k, v in cv_orig.items()},
               curves_norm={k: dict(steps=v[0], bytes=v[1], rel=v[2]) for k, v in cv_norm.items()},
               curves_cent={k: dict(steps=v[0], bytes=v[1], rel=v[2]) for k, v in cv_cent.items()})
    print(json.dumps(out, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
