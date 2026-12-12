"""ds-r1c CPU probe: per-layer cost and drop-distortion of v10's keep selection.

For each of the 36 layers, K and V, using the fixed per-head KLT that v10 ships (klt_v1.pt:head_all) and the
current steps, report

  ncol   coded coefficients per kept row (a column is coded when its fitted spread clears the step, v10._groups),
         so bytes per kept row is proportional to it.  This is the PRICE of keeping a row in that layer.
  drop   the KV energy (real units, per head) carried by the rows a keep fraction p would drop.  This is the
         COST of dropping them, before any model sensitivity.

Nothing here needs the model: it is the cost/distortion side of the per-layer keep allocation only.

    python notes/r1c_probe.py --out notes/r1c_layers.json
"""
import argparse
import os
import json
import math
from pathlib import Path

import torch

CAP = Path(os.environ.get("KVH_CAPTURED", str(Path.home() / "tmp/compress-hackathon-prep/kv1211/autocache-search/captured")))
SINK, TAIL, HEAD = 4, 128, 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captured", default=str(CAP / "generic4k.pt"))
    ap.add_argument("--klt", default=str(CAP / "klt_v1.pt"))
    ap.add_argument("--step", default="1.6,1.5", help="KVH_STEP_K,KVH_STEP_V of the reference config")
    ap.add_argument("--keep", default="0.2,0.15,0.12,0.09,0.05", help="keep fractions whose dropped energy to report")
    ap.add_argument("--out", default="notes/r1c_layers.json")
    a = ap.parse_args()
    steps = [float(x) for x in a.step.split(",")]
    keeps = [float(x) for x in a.keep.split(",")]

    store = torch.load(a.klt, map_location="cpu", weights_only=True)
    basis, var = store["head_all"]          # [layers, 2, heads, dim, dim], [layers, 2, heads, dim]
    basis, var = basis.float(), var.float()
    kv = torch.load(a.captured, map_location="cpu", weights_only=True)
    if isinstance(kv, dict):
        kv = kv.get("kv") or kv.get("layers") or list(kv.values())[0]
    L = len(kv)
    rows = []
    for l, pair in enumerate(kv):
        rec = dict(layer=l)
        for j, name in enumerate("KV"):
            x = pair[j][0].float().transpose(0, 1)          # [tokens, heads, dim]
            n = x.shape[0]
            body = x[SINK:n - TAIL]                         # the rows the keep fraction applies to
            mu = body.mean(0)
            s = (body - mu).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
            xs = (body - mu) / s[None, :, None]
            # coefficient spread actually measured on this capture, against the fitted one the packer ships
            y = torch.stack([xs[:, h] @ basis[l, j, h] for h in range(xs.shape[1])])   # [heads, rows, dim]
            vfit = var[l, j].double().clamp_min(1e-24).sqrt()
            vmeas = y.double().pow(2).mean(1).clamp_min(1e-24).sqrt()                  # [heads, dim]
            b = (2 * (vfit / steps[j]).log2()).round().long()
            bm = (2 * (vmeas / steps[j]).log2()).round().long()
            coded = (b >= -4).sum(-1).double()               # v10.BIN_LO
            coded_m = (bm >= -4).sum(-1).double()
            # dropped-energy profile: rows ordered by their real KV norm (the best case for dropping)
            energy = (body - mu).pow(2).sum(-1).mean(-1)      # per row, averaged over heads, real units
            order = energy.argsort(descending=True)
            total = energy.double().sum()
            prof = {}
            for p in keeps:
                k = max(int(round(p * energy.numel())), 1)
                prof[f"{p:g}"] = float(1 - energy[order[:k]].double().sum() / total)
            rec[name] = dict(
                rms=float(s.mean()), rms_head=[float(v) for v in s.flatten()],
                ncol_fit=float(coded.mean()), ncol_fit_head=[float(v) for v in coded],
                ncol_meas=float(coded_m.mean()), ncol_meas_head=[float(v) for v in coded_m],
                spread_ratio=float((vmeas / vfit).median()),
                dropped_frac=prof,
                energy_top10=float(energy[order[:max(1, energy.numel() // 10)]].double().sum() / total),
            )
        rows.append(rec)
        print(f"layer {l:2d} K ncol={rec['K']['ncol_fit']:.0f}/{rec['K']['ncol_meas']:.0f} "
              f"rms={rec['K']['rms']:.2f} drop@.1={rec['K']['dropped_frac']['0.12']:.3f} | "
              f"V ncol={rec['V']['ncol_fit']:.0f}/{rec['V']['ncol_meas']:.0f} "
              f"rms={rec['V']['rms']:.2f} drop@.1={rec['V']['dropped_frac']['0.12']:.3f}", flush=True)
        pass

    for name in "KV":
        col = [r[name]["ncol_fit"] for r in rows]
        rms = [r[name]["rms"] for r in rows]
        drop = [r[name]["dropped_frac"]["0.12"] for r in rows]
        for label, vals in (("ncol_fit", col), ("rms", rms), ("dropped_energy@.1", drop)):
            lo, hi = min(vals), max(vals)
            print(f"{name} {label}: min {lo:.3g} (L{vals.index(lo)}) max {hi:.3g} (L{vals.index(hi)}) "
                  f"spread {hi / max(lo, 1e-12):.2f}x")
    Path(a.out).write_text(json.dumps(dict(step=steps, keeps=keeps, sink=SINK, tail=TAIL, layers=rows)))


if __name__ == "__main__":
    main()
