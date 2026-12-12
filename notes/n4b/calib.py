"""Calibrate the N4 anchor: does L18K rank-256 -> 0.0419 reproduce, and under which coordinates?"""
import os, sys, torch, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kvhack", "solutions"))
from v10 import rope, rope_cos_sin
CAP = os.path.expanduser("~/tmp/compress-hackathon-prep/kv1211/autocache-search/captured")
torch.set_num_threads(2)

kv = torch.load(f"{CAP}/generic16k.pt", map_location="cpu", weights_only=False)
K, V = kv["layers"][18]
cos, sin = rope_cos_sin(K.shape[2], 128, "cpu")
kd = rope(K[0].float().transpose(0, 1), cos, sin, inverse=True)   # [T,8,128]
vd = V[0].float().transpose(0, 1)
a, b = 4, 16384 - 128
kd, vd = kd[a:b], vd[a:b]
print("rows", kd.shape)

def norm(x, mode):
    if mode == "raw":
        return x.reshape(x.shape[0], -1)
    if mode == "block":   # one mean + one RMS for the whole 1024 block
        x = x.reshape(x.shape[0], -1)
        mu = x.mean(0, keepdim=True); s = (x - mu).pow(2).mean().sqrt()
        return (x - mu) / s
    if mode == "head":    # per-head mean + per-head RMS, then flattened
        mu = x.mean(0, keepdim=True)
        y = x - mu
        s = y.pow(2).mean(dim=(0, 1), keepdim=True).sqrt()
        return (y / s).reshape(x.shape[0], -1)
    raise ValueError(mode)

for kind, src in (("K", kd), ("V", vd)):
    for mode in ("raw", "block", "head"):
        X = norm(src, mode).numpy().astype(np.float64)
        tr, va = X[:8192], X[8192:12288]
        mu = tr.mean(0)
        tr, va = tr - mu, va - mu
        # top-256 basis of the train set
        U, S, Vt = np.linalg.svd(tr, full_matrices=False)
        B = Vt[:256].T
        z = tr @ B
        res_tr = np.linalg.norm(tr - z @ B.T) / np.linalg.norm(tr)
        zv = va @ B
        res_va = np.linalg.norm(va - zv @ B.T) / np.linalg.norm(va)
        print(f"L18{kind} {mode:6s} rank256  train {res_tr:.4f}  val {res_va:.4f}")
