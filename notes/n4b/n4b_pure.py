"""N4b part 3: the equal-assets arm.  A pure factorised nonlinear decoder
      xhat = phi(z V) U ,  V: 256 x h, U: h x 1024,   params = h*(256+1024)
priced against linear rank r at the same stored bytes.  Closed form (LSQ on the features), so the
result is the best fit of that architecture, not an SGD accident.  h=204 costs 261k = the anchor's 262k.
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
rng = np.random.default_rng(0)


def rel(a, b):
    return float(((a - b) ** 2).sum() / (b ** 2).sum())


def split(X):
    tr, va, te = X[:NTR], X[NTR:NTR + NVA], X[NTR + NVA:]
    mu = tr.mean(0, keepdims=True)
    tr, va, te = tr - mu, va - mu, te - mu
    sc = np.sqrt((tr ** 2).mean())
    return tr / sc, va / sc, te / sc


def lstsq(F, Y, lam):
    G = F.T @ F
    G[np.diag_indices_from(G)] += lam
    return np.linalg.solve(G, F.T @ Y)


def main():
    t0 = time.time()
    kv = torch.load(f"{CAP}/generic16k.pt", map_location="cpu", weights_only=False)
    out = {}
    for l in (0, 18, 35):
        K, V = kv["layers"][l]
        cos, sin = rope_cos_sin(K.shape[2], 128, "cpu")
        srcs = [("K", rope(K[0].float().transpose(0, 1), cos, sin, inverse=True)),
                ("V", V[0].float().transpose(0, 1))]
        for kind, src in srcs:
            name = f"L{l}{kind}"
            tr, va, te = split(src[A0:A1].reshape(-1, 1024).numpy().astype(np.float32))
            U, S, Vt = np.linalg.svd(tr, full_matrices=False)
            B = np.ascontiguousarray(Vt[:256].T)
            ztr, zva, zte = tr @ B, va @ B, te @ B
            o = {"lin": {}, "pure": {}}
            for r in (64, 128, 204, 256, 512, 1024):
                Br = np.ascontiguousarray(Vt[:r].T)
                o["lin"][r] = {"val": rel(va @ Br @ Br.T, va), "bytes": 1024 * r}
            for h in (204, 512, 1024):
                for tag, phi in (("tanh", np.tanh), ("sq", lambda z: z * z),
                                 ("relu", lambda z: np.maximum(z, 0))):
                    W = (rng.standard_normal((256, h)) / 16.0).astype(np.float32)
                    Ftr, Fva = phi(ztr @ W), phi(zva @ W)
                    m, sd = Ftr.mean(0), Ftr.std(0) + 1e-8
                    Ftr = np.concatenate([(Ftr - m) / sd, np.ones((NTR, 1), np.float32)], 1)
                    Fva = np.concatenate([(Fva - m) / sd, np.ones((Fva.shape[0], 1), np.float32)], 1)
                    best = min(((rel(Fva @ lstsq(Ftr, tr, lam), va), lam)
                                for lam in (1e-2, 1.0, 10.0, 100.0, 1e3)))
                    nb = h * (256 + 1024) + h + 256 * h // 2   # U, V at int8 (V 4-bit) + bias + scales
                    o["pure"][f"{tag}_h{h}"] = {"val": best[0], "lam": best[1], "bytes": int(nb)}
            out[name] = o
            print(f"[{time.time()-t0:6.1f}s] {name}", flush=True)
        kv["layers"][l] = None
        del K, V
    with open(f"{OUT}/n4b_pure.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"done {time.time()-t0:.1f}s")


main()
