"""N4b: is there a PARAMETER-EFFICIENT nonlinear decoder that beats linear at equal assets bytes?

Coordinate: generic16k, body rows 4..16256 (16252), split 8192 / 4096 / 4096, mean of train removed,
block = one (layer, kind) = 8 heads x 128 dims = 1024.  De-RoPE'd K (the codec's own inverse rope), V raw.
Metric: relative residual ENERGY ||x-xhat||^2/||x||^2 on val (and test), plus its norm ratio.
Anchor (brief): L18K rank-256, 262144 params, 0.0419.  Measured here: 0.0462 energy / 0.2149 norm.

Arms, every one priced in stored assets bytes:
  LIN-r        xhat = z B^T, B = top-r PCA of train                    1024r params
  EW-phi-r     xhat = sum_j u_j phi(z_j)   (same params as LIN-r!)     1024r params
  RF-K-r       xhat = z B^T + sum_k u_k phi(z W_k)                     r*1024 + K(r+1024)
  MLP-h-r      xhat = z B^T + tanh(z A + a) C   (init at 0, Adam)      r*1024 + h(r+1024)
  SHARED       one B for all 36 layers of a kind + per-layer rank-1 head
  4-bit        LIN-r with the basis stored 4-bit (measured quantisation cost)
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kvhack", "solutions"))
from v10 import rope, rope_cos_sin
CAP = os.path.expanduser("~/tmp/compress-hackathon-prep/kv1211/autocache-search/captured")
torch.set_num_threads(2)
A0, A1 = 4, 16384 - 128
NTR, NVA, NTE = 8192, 4096, 4096
OUT = os.path.dirname(os.path.abspath(__file__))


def blocks(layers):
    """[(name, x_all[T,1024] float32)] for the given layers, K de-RoPE'd."""
    kv = torch.load(f"{CAP}/generic16k.pt", map_location="cpu", weights_only=False)
    out = []
    for l in layers:
        K, V = kv["layers"][l]
        cos, sin = rope_cos_sin(K.shape[2], 128, "cpu")
        kd = rope(K[0].float().transpose(0, 1), cos, sin, inverse=True)[A0:A1].reshape(-1, 1024)
        vd = V[0].float().transpose(0, 1)[A0:A1].reshape(-1, 1024)
        out.append((f"L{l}K", kd.numpy().astype(np.float32)))
        out.append((f"L{l}V", vd.numpy().astype(np.float32)))
        kv["layers"][l] = None
        del K, V, kd, vd
    del kv
    return out


def split(X):
    tr, va, te = X[:NTR], X[NTR:NTR + NVA], X[NTR + NVA:]
    nte = te.shape[0]
    mu = tr.mean(0, keepdims=True)
    tr, va, te = tr - mu, va - mu, te - mu
    sc = np.sqrt((tr ** 2).mean())
    return tr / sc, va / sc, te / sc, mu, sc


def rel(a, b):
    return float(((a - b) ** 2).sum() / (b ** 2).sum())


def pca(tr, r):
    # economy SVD of the train matrix; basis = top-r right singular vectors
    U, S, Vt = np.linalg.svd(tr, full_matrices=False)
    return np.ascontiguousarray(Vt[:r].T)


def lstsq(F, Y, lam=1e-6):
    G = F.T @ F
    G[np.diag_indices_from(G)] += lam * np.trace(G) / G.shape[0]
    return np.linalg.solve(G, F.T @ Y)


def lin_bytes(r, bits=8):
    return int(1024 * r * bits / 8)


def run_block(name, X, r_grid, ks, mlp_h, seed=0):
    tr, va, te, mu, sc = split(X)
    res = {"block": name, "lin": {}, "ew": {}, "rf": {}, "mlp": {}}
    rng = np.random.default_rng(seed)
    Bs = {}
    for r in r_grid:
        B = pca(tr, r)
        Bs[r] = B
        ztr, zva, zte = tr @ B, va @ B, te @ B
        rtr = tr - ztr @ B.T
        res["lin"][r] = {"val": rel(zva @ B.T, va), "test": rel(zte @ B.T, te),
                         "params": 1024 * r, "bytes": lin_bytes(r)}
        # 4-bit basis: one scale per column, uniform 15-level grid (a real packed form would be
        # 2 codes/byte; the quantisation cost is what matters here)
        q = np.round(B / (np.abs(B).max(0, keepdims=True) / 7.0)).clip(-7, 7)
        Bq = q * (np.abs(B).max(0, keepdims=True) / 7.0)
        res["lin"][r]["val_4bit"] = rel(zva @ Bq.T, va)
        res["lin"][r]["bytes_4bit"] = lin_bytes(r, 4)
        # EW-phi: same parameter count as LIN-r, features phi(z_j), u fitted by least squares
        for pname, phi in (("id", lambda z: z), ("sq", lambda z: z * z),
                           ("abs", np.abs), ("tanh", np.tanh), ("sq+id", None)):
            Ftr = np.concatenate([ztr, ztr * ztr], 1) if pname == "sq+id" else phi(ztr)
            Fva = np.concatenate([zva, zva * zva], 1) if pname == "sq+id" else phi(zva)
            Fte = np.concatenate([zte, zte * zte], 1) if pname == "sq+id" else phi(zte)
            npar = Ftr.shape[1] * 1024
            u = lstsq(Ftr, tr)
            res["ew"][f"{pname}@{r}"] = {"val": rel(Fva @ u, va), "test": rel(Fte @ u, te),
                                         "params": int(npar), "bytes": int(npar),
                                         "rank_equiv_feats": int(Ftr.shape[1])}
        del ztr, zva, zte, rtr
    # RF-K: random features of z on top of LIN-r; the control is phi=id at the same K
    for r in [x for x in r_grid if x in (64, 256, 512)]:
        B = Bs[r]
        ztr, zva, zte = tr @ B, va @ B, te @ B
        rtr, rva, rte = tr - ztr @ B.T, va - zva @ B.T, te - zte @ B.T
        for K in ks:
            W = rng.standard_normal((r, K)).astype(np.float32) / np.sqrt(r)
            for pname, phi in (("id", lambda f: f), ("tanh", np.tanh), ("sq", lambda f: f * f)):
                Ftr = np.concatenate([phi(ztr @ W), np.ones((NTR, 1), np.float32)], 1)
                Fva = np.concatenate([phi(zva @ W), np.ones((NVA, 1), np.float32)], 1)
                Fte_n = zte.shape[0]
                Fte = np.concatenate([phi(zte @ W), np.ones((Fte_n, 1), np.float32)], 1)
                u = lstsq(Ftr, rtr)
                nb = 1024 * r + (K + 1) * (r + 1024)
                key = f"{pname}K{K}@{r}"
                res["rf"][key] = {"val": rel(rva - Fva @ u, va) if False else
                                  rel(zva @ B.T + Fva @ u, va),
                                  "test": rel(zte @ B.T + Fte @ u, te),
                                  "params": int(nb), "bytes": int(nb),
                                  "K": K, "r": r}
                del Ftr, Fva, Fte, u
            del W
        del ztr, zva, zte, rtr, rva, rte
    # MLP-h: nonlinearity as a correction on top of LIN-r, Adam, early stop on val
    for r in [x for x in r_grid if x in (256,)]:
        B = Bs[r]
        ztr, zva, zte = tr @ B, va @ B, te @ B
        for h in mlp_h:
            t0 = time.time()
            torch.manual_seed(seed)
            A = torch.zeros(r, h, requires_grad=True)
            al = torch.zeros(h, requires_grad=True)
            C = torch.zeros(h, 1024, requires_grad=True)
            Bt = torch.from_numpy(B)
            Xtr, Xva, Xte = map(torch.from_numpy, (tr, va, te))
            Ztr, Zva, Zte = map(torch.from_numpy, (ztr, zva, zte))
            base_tr, base_va, base_te = Ztr @ Bt.T, Zva @ Bt.T, Zte @ Bt.T
            opt = torch.optim.Adam([A, al, C], lr=3e-3)
            best, best_ep, bad = 1e9, -1, 0
            for ep in range(250):
                perm = torch.randperm(NTR)[:4096]
                pred = base_tr[perm] + torch.tanh(Ztr[perm] @ A + al) @ C
                loss = ((pred - Xtr[perm]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    v = ((base_va + torch.tanh(Zva @ A + al) @ C - Xva) ** 2).mean().item()
                if v < best * (1 - 1e-5):
                    best, best_ep, bad = v, ep, 0
                else:
                    bad += 1
                    if bad >= 25: break
            with torch.no_grad():
                pv = base_va + torch.tanh(Zva @ A + al) @ C
                pt = base_te + torch.tanh(Zte @ A + al) @ C
            npar = 1024 * r + h * (r + 1024) + h
            res["mlp"][f"h{h}@{r}"] = {"val": rel(pv.numpy(), va), "test": rel(pt.numpy(), te),
                                       "params": int(npar), "bytes": int(npar),
                                       "epochs": best_ep + 1, "sec": round(time.time() - t0, 1)}
            del A, al, C, Xtr, Xva, Xte, Ztr, Zva, Zte
    return res


def shared_basis(blk_list, r):
    """One basis for all 36 layers of a kind: fit on the pooled train rows, then a per-layer rank-1 head."""
    pooled = np.concatenate([b[0] for b in blk_list], 0)
    B = pca(pooled, r)
    out = {}
    for name, (tr, va, te, _, _) in blk_list:
        zva = va @ B
        out[name] = rel(zva @ B.T, va)
    return B, out


def main():
    t0 = time.time()
    LAY = [0, 18, 35]
    blks = blocks(LAY)
    data = {n: split(X) for n, X in blks}
    out = {"meta": {"capture": "generic16k.pt", "body": [A0, A1], "split": [NTR, NVA, NTE],
                    "coords": "K de-RoPE inverse, V raw, block mean of train removed, one block RMS",
                    "metric": "relative residual energy on val / test",
                    "anchor_measured": None}}
    r_grid = [8, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024]
    ks = [64, 256, 1024]
    mlp_h = [204, 512]
    for name, X in blks:
        print(f"[{time.time()-t0:6.1f}s] {name}", flush=True)
        hh = mlp_h if name in ("L18K", "L18V") else []
        rr = r_grid if not hh else r_grid
        out[name] = run_block(name, X, rr, ks, hh)
        if "L18K" in out:
            out["meta"]["anchor_measured"] = out["L18K"]["lin"][256]["val"]
        with open(f"{OUT}/n4b_raw.json", "w") as f:
            json.dump(out, f, indent=1)
    # weight sharing across all 36 layers of each kind: pooled Gram over the train rows of 36 layers
    del blks, data
    kv = torch.load(f"{CAP}/generic16k.pt", map_location="cpu", weights_only=False)
    for kind, j in (("K", 0), ("V", 1)):
        Gram = np.zeros((1024, 1024), np.float64)
        valrows, ownB = {}, {}
        for l in range(36):
            K, V = kv["layers"][l]
            if j == 0:
                cos, sin = rope_cos_sin(K.shape[2], 128, "cpu")
                x = rope(K[0].float().transpose(0, 1), cos, sin, inverse=True)
            else:
                x = V[0].float().transpose(0, 1)
            x = x[A0:A1].reshape(-1, 1024).numpy().astype(np.float32)
            tr, va, te, mu, sc = split(x)
            Gram += (tr.T @ tr).astype(np.float64)
            valrows[l] = va
            ownB[l] = pca(tr, 256)
            del K, V, x, tr, te
        w, Vt = np.linalg.eigh(Gram / (36 * NTR))
        order = np.argsort(-w)
        for r in (64, 256, 512):
            B = np.ascontiguousarray(Vt[:, order[:r]])
            per = {f"L{l}{kind}": rel(valrows[l] @ B @ B.T, valrows[l]) for l in valrows}
            own = {f"L{l}{kind}": rel(valrows[l] @ ownB[l] @ ownB[l].T, valrows[l]) for l in valrows}
            out[f"shared_{kind}_{r}"] = {
                "per_layer_val": per, "mean_val": float(np.mean(list(per.values()))),
                "own_mean_val": float(np.mean(list(own.values()))),
                "bytes_total_all_layers": lin_bytes(r),
                "bytes_per_block_if_shared": lin_bytes(r) / 36.0}
        print(f"[{time.time()-t0:6.1f}s] shared {kind} done", flush=True)
        del Gram, valrows, ownB
    with open(f"{OUT}/n4b_raw.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"done {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
