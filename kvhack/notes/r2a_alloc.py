"""r2a: offline study of how the 1280/768-rank PCA coefficients spend their bits.

Reads the captured public KV, rebuilds the exact standardised block matrices of the frozen parent,
and reports per-component variance / entropy so that an allocation can be chosen without a GPU.
"""
import importlib.util
import json
import os
import sys

import torch

torch.set_num_threads(2)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAP = os.path.expanduser("~/tmp/compress-hackathon-prep/kv1211/autocache-search/captured")
PARENT = os.path.join(ROOT, "kvhack/solutions/r2a_parent.py")
ASSETS = os.path.expanduser("~/compress-loop-worktrees/p1-pca145/out/p1_pca145_b3/assets.pt")


def load_parent():
    os.environ["KVH_PCA_ASSETS"] = ASSETS
    spec = importlib.util.spec_from_file_location("r2a_parent", PARENT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def entropy_cols(q):
    """[n, r] int32 -> [r] float bits per column (n * H(column))."""
    n, r = q.shape
    out = torch.empty(r, dtype=torch.float64)
    for lo in range(0, r, 128):
        blk = q[:, lo:lo + 128]
        rr = blk.shape[1]
        mn = blk.min(0).values
        w = int((blk.max(0).values - mn).max()) + 1
        idx = (blk - mn) + torch.arange(blk.shape[1])[None, :] * w
        c = torch.bincount(idx.flatten().long(), minlength=blk.shape[1] * w).view(blk.shape[1], w).double()
        p = c / n
        out[lo:lo + rr] = -(c * torch.where(p > 0, p.log2(), torch.zeros_like(p))).sum(1)
    return out


def main():
    mod = load_parent()
    f = 1.1369
    a = torch.load(ASSETS, map_location="cpu", weights_only=True)
    kv4 = torch.load(os.path.join(CAP, "generic4k.pt"), map_location="cpu", weights_only=True)
    print("kv4 keys", type(kv4), len(kv4))
    kv = kv4["layers"]
    n = kv[0][0].shape[2]
    L, H, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[3]
    print("L,H,n,d", L, H, n, d)
    cos, sin = mod.rope_cos_sin(n, d, torch.device("cpu"))
    n1 = n - 1
    report = {"f": f, "n": n, "mats": []}
    coeffs = {}
    for b, layers in enumerate(a["blocks"]):
        for j in (0, 1):
            m = 2 * b + j
            e = a["mats"][m]
            r = 1280 if j == 0 else 768
            U = (e["Uq"].float() * e["Us"].float()[None, :])[:, :r].contiguous()
            off, scale = e["off"].float(), e["scale"].float()
            X = mod.block_matrix([(K[:, :, 1:], V[:, :, 1:]) for K, V in kv], list(layers), j, cos[1:], sin[1:])
            X.sub_(off).div_(scale)
            c = X @ U
            del X
            lam = c.pow(2).mean(0)
            q = torch.round(c / f).to(torch.int32)
            ent = entropy_cols(q) / n  # bits per token per component
            coeffs[m] = (c, lam)
            rec = {"m": m, "kind": "KV"[j], "r": r,
                   "bpt": float(ent.sum() / 8),
                   "lam": [float(lam[i]) for i in (0, 1, 64, 256, 511, 512, 767, 1023, 1279) if i < r],
                   "lam_min": float(lam.min()), "lam_at_r": float(lam[-1]),
                   "ent_frac_head80": float(ent[: int(r * 0.8)].sum() / ent.sum()),
                   "n_below_f2_12": int((lam < f * f / 12).sum()),
                   "ent_top10": [float(x) for x in ent[:10]],
                   "ent_tail10": [float(x) for x in ent[-10:]],
                   "n_ent_lt_0.05": int((ent < 0.05).sum()),
                   "n_ent_lt_0.2": int((ent < 0.2).sum())}
            report["mats"].append(rec)
            print(json.dumps(rec))
            del c, q, ent, lam
    report["total_bpt_ent"] = sum(m["bpt"] for m in report["mats"])
    print("total entropy B/token (no tables/sink):", report["total_bpt_ent"])
    json.dump(report, open(os.path.join(ROOT, "kvhack/notes/r2a_alloc_4k.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
