"""r2a part 2: where the bytes go, and what a two-level (head/tail) step buys.

Tail = the components the rank arms showed to be worth +3.2 points; head = the rest.
Everything is measured on the captured public 4k KV with the frozen b3 assets.
"""
import importlib.util
import json
import os

import torch

torch.set_num_threads(2)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAP = os.path.expanduser("~/tmp/compress-hackathon-prep/kv1211/autocache-search/captured")
PARENT = os.path.join(ROOT, "kvhack/solutions/r2a_parent.py")
ASSETS = os.path.expanduser("~/compress-loop-worktrees/p1-pca145/out/p1_pca145_b3/assets.pt")
F0 = 1.1369


def load_parent():
    os.environ["KVH_PCA_ASSETS"] = ASSETS
    spec = importlib.util.spec_from_file_location("r2a_parent", PARENT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ent_cols(q):
    n, r = q.shape
    out = torch.empty(r, dtype=torch.float64)
    for lo in range(0, r, 128):
        blk = q[:, lo:lo + 128]
        rr = blk.shape[1]
        mn = blk.min(0).values
        w = int((blk.max(0).values - mn).max()) + 1
        idx = (blk - mn) + torch.arange(rr)[None, :] * w
        c = torch.bincount(idx.flatten().long(), minlength=rr * w).view(rr, w).double()
        p = c / n
        out[lo:lo + rr] = -(c * torch.where(p > 0, p.log2(), torch.zeros_like(p))).sum(1)
    return out


def main():
    mod = load_parent()
    a = torch.load(ASSETS, map_location="cpu", weights_only=True)
    kv = torch.load(os.path.join(CAP, "generic4k.pt"), map_location="cpu", weights_only=True)["layers"]
    n = kv[0][0].shape[2]
    d = kv[0][0].shape[3]
    cos, sin = mod.rope_cos_sin(n, d, torch.device("cpu"))
    tot = {}
    lam_all = {}
    for b, layers in enumerate(a["blocks"]):
        for j in (0, 1):
            m = 2 * b + j
            e = a["mats"][m]
            r = 1280 if j == 0 else 768
            U = (e["Uq"].float() * e["Us"].float()[None, :])[:, :r].contiguous()
            X = mod.block_matrix([(K[:, :, 1:], V[:, :, 1:]) for K, V in kv], list(layers), j, cos[1:], sin[1:])
            X.sub_(e["off"].float()).div_(e["scale"].float())
            c = X @ U
            del X
            lam_all[m] = c.pow(2).mean(0)
            ent = ent_cols(torch.round(c / F0).to(torch.int32)) / n
            tot[m] = (ent, c)
            del c
    # byte concentration at the parent's own allocation
    conc = {}
    for m, (ent, _) in tot.items():
        e = ent
        conc[m] = {f"top{k}_share": float(e[:k].sum() / e.sum()) for k in (16, 32, 64, 128, 256)}
        conc[m]["mean_bits"] = float(e.mean())
        conc[m]["bpt"] = float(e.sum() / 8)
    base = sum(v[0].sum() for v in tot.values()) / 8
    print("parent B/token (entropy only):", float(base), "ratio:", 147456 / base)
    print(json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in conc.items()}, indent=0))

    rows = []
    for cutk, cutv in ((1280, 768), (1088, 653), (960, 576), (832, 499), (640, 384)):
        for fh in (1.1369, 2.0, 3.0, 4.0, 6.0, 9.0, 14.0, 22.0):
            bpt, mse, sig, mse_h, mse_t = 0.0, 0.0, 0.0, 0.0, 0.0
            for m, (ent, c) in tot.items():
                r = c.shape[1]
                cut = cutk if (m % 2 == 0) else cutv
                cut = min(cut, r)
                fv = torch.full((r,), float(fh), dtype=torch.float32)
                fv[cut:] = F0
                q = torch.round(c / fv).to(torch.int32)
                bpt += float(ent_cols(q).sum()) / 8 / n
                lam = lam_all[m]
                dd = fv.double().pow(2) / 12.0
                mse += float(dd.sum())
                sig += float(lam.double().sum())
                mse_h += float(dd[:cut].sum())
                mse_t += float(dd[cut:].sum())
            rows.append({"cutk": cutk, "cutv": cutv, "f_head": fh, "bpt": round(bpt, 1),
                         "ratio": round(147456 / bpt, 1), "rel_mse": round((mse / sig) ** 0.5, 4),
                         "mse_h_frac": round(mse_h / mse, 3), "mse_t_frac": round(mse_t / mse, 3)})
            print(json.dumps(rows[-1]))
    json.dump({"base_bpt": float(base), "conc": conc, "rows": rows},
              open(os.path.join(ROOT, "kvhack/notes/r2a_two_level.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
