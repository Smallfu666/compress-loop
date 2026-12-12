"""ds-r6b, metric check: the same K/V step sweep measured in the codec's *normalised* coordinates.

v10's KVH_LOG relative error is in the original coordinates: err / sum((x0*s + mu)^2).  For K, mu (the de-RoPE'd
per-head mean) is a large part of that denominator, so the log's rel_k is diluted relative to the error the
attention actually sees per head.  The codec's own distortion model works in the normalised coordinates
(per-head unit variance, mu removed), where the relative squared error of a kept row is
    (sum over dead columns of y^2 + sum over live columns of (q*step - y)^2) / sum over all columns of y^2.
This script measures that, exactly, for the same keep mask, basis and steps as dsr6b_kvstep.py, and also the
centred original-space variant (normalised error weighted by the head's s^2).

Every piece that has to match the codec (RoPE inverse, per-head centring, the keep mask, the basis, the
per-column spread cutoff) is imported from kvhack/solutions/v10.py rather than re-derived.

Usage:
  uv run --frozen python kvhack/tools/dsr6b_metric.py --kv $KV/generic4k.pt --assets ... --scores ... \
      --keep 0.12 --steps 1.0,1.3,1.6,2.0,2.5 --out /tmp/dsr6b/metric.json
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "solutions"))
import v10  # noqa: E402

BIN_LO = v10.BIN_LO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--keep", type=float, default=0.12)
    ap.add_argument("--tailstep", type=float, default=0.5)
    ap.add_argument("--steps", default="1.0,1.3,1.6,2.0,2.5")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    kv = torch.load(a.kv, map_location="cpu", weights_only=False)["layers"]
    sc = torch.load(a.scores, map_location="cpu", weights_only=False)["kvzap"].float()
    aset = v10.load_assets(a.assets)
    B = v10.orthonormal(aset["q"], aset["scale"], torch.device("cpu"))
    var = aset["var"].float()
    steps = [float(x) for x in a.steps.split(",")]

    L = len(kv)
    n = kv[0][0].shape[2]
    H, d = kv[0][0].shape[1], kv[0][0].shape[3]
    nsink, nbody, ntail = v10.SINK, n - v10.SINK, min(v10.TAIL, n - v10.SINK)
    cos, sin = v10.rope_cos_sin(n, d, torch.device("cpu"))
    # v10._select with the shipped KVzap scores: one global top-m over the body, the last ntail rows forced.
    S = sc[:, :, :n]
    body = S[:, :, nsink:].clone()
    body[:, :, nbody - ntail:] = float("inf")
    flat = body.reshape(-1)
    m = min(flat.numel(), max(int(round(a.keep * flat.numel())), L * H * ntail))
    keepm = torch.zeros(flat.numel(), dtype=torch.bool)
    keepm[flat.argsort(descending=True)[:m]] = True
    mask = keepm.view(L, H, nbody)

    # accumulators: [step][kind] -> (err_norm, den_norm, err_cent, den_cent, live_cols, rows)
    acc = {s: {j: dict(en=0.0, dn=0.0, ec=0.0, dc=0.0, live=0.0, rows=0) for j in (0, 1)} for s in steps}
    for l in range(L):
        for j in (0, 1):
            raw = kv[l][j][0].float().transpose(0, 1)  # [tokens, heads, dim]
            if j == 0:
                raw = v10.rope(raw, cos, sin, inverse=True)
            bodyx = raw[nsink:]
            mu = bodyx.mean(0)
            s_ = (bodyx - mu).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
            xn = (bodyx - mu) / s_[None, :, None]
            for h in range(H):
                rows = mask[l, h].nonzero().flatten()  # kept body rows, ascending in token order
                if rows.numel() == 0:
                    continue
                ntl = min(ntail, rows.numel())
                y = xn[rows, h] @ B[l, j, h]  # [nrow, dim]
                yy = y.pow(2)
                for st in steps:
                    for part, sl, step in (("body", slice(0, rows.numel() - ntl), st),
                                           ("tail", slice(rows.numel() - ntl, rows.numel()), st * a.tailstep)):
                        if sl.stop <= sl.start:
                            continue
                        v = var[l, j, h].double().clamp_min(1e-24).sqrt()
                        live = (2 * (v / step).log2()).round().long() >= BIN_LO
                        ys = y[sl]
                        q = (ys / step).round()
                        e = (q * step - ys).pow(2)
                        en = float(e[:, live].sum()) + float(ys[:, ~live].pow(2).sum())
                        dn = float(ys.pow(2).sum())
                        r = acc[st][j]
                        r["en"] += en
                        r["dn"] += dn
                        r["ec"] += en * float(s_[h]) ** 2
                        r["dc"] += dn * float(s_[h]) ** 2
                        r["live"] += float(live.sum()) * ys.shape[0]
                        r["rows"] += ys.shape[0]
    out = dict(kv=os.path.basename(a.kv), keep=a.keep, tailstep=a.tailstep, steps=steps, n=n, rows=m,
               per_step={})
    for st in steps:
        row = {}
        for j, name in enumerate(("K", "V")):
            r = acc[st][j]
            row[name] = dict(rel_norm=r["en"] / r["dn"], rel_cent=r["ec"] / r["dc"],
                             live_columns=r["live"] / max(r["rows"], 1), rows=r["rows"],
                             err_norm=r["en"], den_norm=r["dn"])
        out["per_step"][st] = row
        print(json.dumps({st: {k: round(v["rel_norm"], 6) for k, v in row.items()}}), flush=True)
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
