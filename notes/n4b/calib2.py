import os, sys, torch, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kvhack", "solutions"))
from v10 import rope, rope_cos_sin
CAP = os.path.expanduser("~/tmp/compress-hackathon-prep/kv1211/autocache-search/captured")
torch.set_num_threads(2)
kv = torch.load(f"{CAP}/generic16k.pt", map_location="cpu", weights_only=False)
K, V = kv["layers"][18]
cos, sin = rope_cos_sin(K.shape[2], 128, "cpu")
kd = rope(K[0].float().transpose(0, 1), cos, sin, inverse=True)
for name, src, sl in (("full-derope", kd, slice(0, 16384)), ("body-derope", kd, slice(4, 16384-128))):
    X = src[sl].reshape(-1, 1024).numpy().astype(np.float64)
    for r in (128, 256, 512):
        tr, va = X[:8192], X[8192:12288]
        mu = tr.mean(0); tr, va = tr - mu, va - mu
        U, S, Vt = np.linalg.svd(tr, full_matrices=False)
        B = Vt[:r].T
        e_tr = ((tr - (tr @ B) @ B.T) ** 2).sum() / (tr ** 2).sum()
        e_va = ((va - (va @ B) @ B.T) ** 2).sum() / (va ** 2).sum()
        print(f"{name:12s} rank{r:4d}  train norm {e_tr**.5:.4f} energy {e_tr:.4f} | val norm {e_va**.5:.4f} energy {e_va:.4f}")
