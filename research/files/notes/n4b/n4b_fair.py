"""N4b part 2: the three arms that must not be strawmen.

  MLP  nonlinearity as a correction, initialised so the gradient is NOT zero (A random, C zero),
       trained on train, early-stopped on val.  This is the fair test of "dense MLP is not worth it".
  4BIT the basis stored 4-bit with one scale per 32-entry group (the standard packed form), so the
       candidate "same 100 MiB holds 2x the parameters" is measured, not assumed.
  EW   per-coordinate nonlinearity with standardised features and a ridge chosen on val.
"""
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kvhack", "solutions"))
from v10 import rope, rope_cos_sin
CAP = os.path.expanduser("~/tmp/compress-hackathon-prep/kv1211/autocache-search/captured")
torch.set_num_threads(2)
A0, A1 = 4, 16384 - 128
NTR, NVA = 8192, 4096
OUT = os.path.dirname(os.path.abspath(__file__))
LAY = [0, 18, 35]


def blocks():
    kv = torch.load(f"{CAP}/generic16k.pt", map_location="cpu", weights_only=False)
    out = []
    for l in LAY:
        K, V = kv["layers"][l]
        cos, sin = rope_cos_sin(K.shape[2], 128, "cpu")
        kd = rope(K[0].float().transpose(0, 1), cos, sin, inverse=True)[A0:A1].reshape(-1, 1024)
        vd = V[0].float().transpose(0, 1)[A0:A1].reshape(-1, 1024)
        out += [(f"L{l}K", kd.numpy().astype(np.float32)), (f"L{l}V", vd.numpy().astype(np.float32))]
        kv["layers"][l] = None
        del K, V, kd, vd
    return out


def split(X):
    tr, va, te = X[:NTR], X[NTR:NTR + NVA], X[NTR + NVA:]
    mu = tr.mean(0, keepdims=True)
    tr, va, te = tr - mu, va - mu, te - mu
    sc = np.sqrt((tr ** 2).mean())
    return tr / sc, va / sc, te / sc


def rel(a, b):
    return float(((a - b) ** 2).sum() / (b ** 2).sum())


def pca(tr, r):
    U, S, Vt = np.linalg.svd(tr, full_matrices=False)
    return np.ascontiguousarray(Vt[:r].T)


def q4_group(B, g=32):
    """4-bit packed basis: one scale per g-entry group, 15-level symmetric grid, packed 2 codes/byte."""
    d, r = B.shape
    flat = B.reshape(d, r // g, g)
    s = np.abs(flat).max(2, keepdims=True) / 7.0
    s = np.where(s == 0, 1.0, s)
    q = np.round(flat / s).clip(-7, 7)
    Bq = (q * s).reshape(d, r)
    codes = q.astype(np.int8).reshape(d, r)
    nbytes = (d * r) // 2 + d * (r // g) * 2      # codes + fp16 scales
    return Bq, nbytes


def lstsq(F, Y, lam):
    G = F.T @ F
    G[np.diag_indices_from(G)] += lam
    return np.linalg.solve(G, F.T @ Y)


def main():
    t0 = time.time()
    out = {}
    for name, X in blocks():
        tr, va, te = split(X)
        o = {"q4": {}, "ew": {}, "mlp": {}}
        for r in (128, 256, 512):
            B = pca(tr, r)
            zva, zte = va @ B, te @ B
            o["q4"][r] = {"int8": rel(zva @ B.T, va), "int8_bytes": 1024 * r}
            for g in (32, 128):
                Bq, nb = q4_group(B, g)
                o["q4"][r][f"q4_g{g}"] = rel(zva @ Bq.T, va)
                o["q4"][r][f"q4_g{g}_bytes"] = int(nb)
            # EW with standardised features, ridge chosen on val
            ztr = tr @ B
            for tag, mk in (("id", lambda z: z), ("sq", lambda z: z * z),
                            ("cube", lambda z: z ** 3), ("relu", lambda z: np.maximum(z, 0)),
                            ("sgnsqrt", lambda z: np.sign(z) * np.abs(z) ** .5),
                            ("cat_sq", lambda z: np.concatenate([z, z * z], 1))):
                Ftr, Fva = mk(ztr), mk(zva)
                m, sd = Ftr.mean(0), Ftr.std(0) + 1e-8
                Ftr, Fva = (Ftr - m) / sd, (Fva - m) / sd
                Ftr = np.concatenate([Ftr, np.ones((NTR, 1), np.float32)], 1)
                Fva = np.concatenate([Fva, np.ones((Fva.shape[0], 1), np.float32)], 1)
                best = None
                for lam in (1e-3, 1e-1, 1.0, 10.0, 100.0):
                    u = lstsq(Ftr, tr, lam)
                    v = rel(Fva @ u, va)
                    if best is None or v < best[0]:
                        best = (v, lam, u)
                o["ew"][f"{tag}@{r}"] = {"val": best[0], "lam": best[1],
                                         "params": int(Ftr.shape[1] * 1024),
                                         "bytes": int(Ftr.shape[1] * 1024),
                                         "feat_dim": int(Ftr.shape[1] - 1)}
        # MLP correction with a non-zero gradient at init
        r = 256
        B = pca(tr, r)
        Bt = torch.from_numpy(B)
        ztr, zva, zte = tr @ B, va @ B, te @ B
        Xtr, Xva, Xte = map(torch.from_numpy, (tr, va, te))
        Ztr, Zva, Zte = map(torch.from_numpy, (ztr, zva, zte))
        base_tr, base_va, base_te = Ztr @ Bt.T, Zva @ Bt.T, Zte @ Bt.T
        for h in (204, 512, 1024):
            torch.manual_seed(0)
            A = (torch.randn(r, h) / np.sqrt(r)).requires_grad_(True)
            al = torch.zeros(h, requires_grad=True)
            C = torch.zeros(h, 1024, requires_grad=True)
            opt = torch.optim.Adam([A, al, C], lr=2e-3)
            best, best_ep, bad = 1e9, -1, 0
            for ep in range(300):
                perm = torch.randperm(NTR)[:4096]
                pred = base_tr[perm] + torch.tanh(Ztr[perm] @ A + al) @ C
                loss = ((pred - Xtr[perm]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    v = rel((base_va + torch.tanh(Zva @ A + al) @ C).numpy(), va)
                    if v < best * (1 - 1e-4):
                        best, best_ep, bad = v, ep, 0
                    else:
                        bad += 1
                        if bad >= 30: break
            with torch.no_grad():
                pv = (base_va + torch.tanh(Zva @ A + al) @ C).numpy()
                pt = (base_te + torch.tanh(Zte @ A + al) @ C).numpy()
            npar = 1024 * r + h * (r + 1024) + h
            o["mlp"][f"h{h}"] = {"val": rel(pv, va), "test": rel(pt, te), "params": int(npar),
                                 "bytes": int(npar), "epochs": best_ep + 1,
                                 "sec": round(time.time() - t0, 1)}
            print(f"  {name} mlp h{h} val {rel(pv, va):.4f} ep {best_ep+1} {time.time()-t0:.0f}s", flush=True)
        out[name] = o
        print(f"[{time.time()-t0:6.1f}s] {name} done", flush=True)
        with open(f"{OUT}/n4b_fair.json", "w") as f:
            json.dump(out, f, indent=1)
    print(f"done {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
