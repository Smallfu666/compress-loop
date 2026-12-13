"""r8a control: is a K/V row predictable from its TEMPORAL neighbours at all (no keep mask involved)?

The reconstruction arms in r8a_cpu.py interpolate across *kept* rows, which are a biased, non-uniform sample.
This control removes the selector entirely and asks the upstream question: at unit temporal distance, how much of a
row's variance around the head mean does its neighbour explain?  If the answer is "almost none", every zero-bit
interpolation family is dead for a reason that does not depend on the mask, the selector or the layer.

Usage: python kvhack/notes/r8a_ctrl.py --kv $KV/generic4k.pt
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "solutions"))
from v10 import rope, rope_cos_sin

SINK = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", required=True)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--out", default="kvhack/out/r8a_ctrl.json")
    a = ap.parse_args()
    torch.set_num_threads(2)
    kv = torch.load(a.kv, map_location="cpu", weights_only=False)["layers"]
    n = kv[0][0][0].shape[1]
    cos, sin = rope_cos_sin(n, 128, "cpu")
    acc = {k: {arm: [0.0, 0.0] for arm in ("prev1", "next1", "avg1", "avg4", "avg16")} for k in ("K", "V")}
    for l in range(len(kv)):
        for kind, j in (("K", 0), ("V", 1)):
            raw = kv[l][j][0].float().permute(1, 0, 2)
            if kind == "K":
                raw = rope(raw, cos, sin, inverse=True)
            body = raw[SINK:]
            mu = body.mean(0)
            s = (body - mu).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
            x = (body - mu) / s[None, :, None]
            nb = x.shape[0]
            idx = torch.arange(a.stride, nb - a.stride, a.stride)
            xd = x[idx]
            preds = {"prev1": x[idx - 1], "next1": x[idx + 1], "avg1": (x[idx - 1] + x[idx + 1]) / 2}
            for w in (4, 16):
                acc_c = torch.zeros_like(xd)
                for o in range(-w, w + 1):
                    if o:
                        acc_c += x[(idx + o).clamp(0, nb - 1)]
                preds[f"avg{w}"] = acc_c / (2 * w)
            den = xd.pow(2).sum().item()
            for arm, p in preds.items():
                acc[kind][arm][0] += (xd - p).pow(2).sum().item()
                acc[kind][arm][1] += den
    res = {k: {arm: (v[0] / v[1]) ** .5 for arm, v in d.items()} for k, d in acc.items()}
    print("rel error around the head mean (1.0 = the mean is as good as the neighbour):")
    for kind in ("K", "V"):
        print(f"  {kind}: " + "  ".join(f"{arm}={v:.4f}" for arm, v in res[kind].items()))
    with open(a.out, "w") as f:
        json.dump(dict(stride=a.stride, rel=res, kv=a.kv), f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
