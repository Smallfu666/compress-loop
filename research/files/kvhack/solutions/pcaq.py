"""pcaq: wider, lower-precision all-position PCA (#162, Codex round 15, experiment 1).

Same fixed cross-layer block PCA as solutions/pca.py (2 blocks x 18 layers, de-RoPEd K, standardised per (layer, head)),
but every component is quantised with a fixed 4-level Gaussian Lloyd-Max quantiser in units of its own eigenvalue's
standard deviation (2 bits, 4 codes per byte, no entropy coding). Ranks default to K 512 / V 1024 per block:
2 x (512 + 1024) x 2 bits = 768 B/token, plus token 0 stored exactly. No importance scoring, every position kept.
Env: KVH_PCA_ASSETS, KVH_PCA_RK, KVH_PCA_RV.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pca  # noqa: E402

THR = torch.tensor([-0.9816, 0.0, 0.9816])
LEV = torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104])


def pack2(q):
    """uint8 codes in 0..3, any shape -> packed bytes (4 per byte), padded."""
    q = q.reshape(-1).to(torch.uint8)
    pad = (-q.numel()) % 4
    if pad:
        q = torch.cat([q, q.new_zeros(pad)])
    q = q.view(-1, 4)
    return q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)


def unpack2(b, count):
    b = b.to(torch.int32)
    q = torch.stack([b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3], 1).reshape(-1)
    return q[:count]


class KVCompressor(pca.KVCompressor):
    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        path = os.environ.get("KVH_PCA_ASSETS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pca_assets.pt"))
        a = torch.load(path, map_location="cpu", weights_only=True)
        for m, M in enumerate(self.mats):
            M["sigma"] = a["mats"][m]["lam"][:M["U"].shape[1]].float().clamp_min(1e-8).sqrt()
        self._dev_cache = None

    @torch.no_grad()
    def compress(self, kv, queries, info):
        dev = kv[0][0].device
        L, n, d = len(kv), kv[0][0].shape[2], kv[0][0].shape[3]
        mats = self._mats(dev)
        cos, sin = pca.rope_cos_sin(n, d, dev)
        sink = torch.stack([torch.stack([kv[l][j][0, :, 0] for l in range(L)]) for j in (0, 1)])
        thr = THR.to(dev)
        codes = []
        for b, layers in enumerate(self.blocks):
            for j in (0, 1):
                M = mats[2 * b + j]
                X = pca.block_matrix([(K[:, :, 1:], V[:, :, 1:]) for K, V in kv], layers, j, cos[1:], sin[1:])
                c = ((X - M["off"]) / M["scale"]) @ M["U"]
                codes.append(pack2(torch.bucketize(c / M["sigma"], thr)).cpu())
                del X, c
        return {"n": n, "codes": codes, "sink": sink.cpu()}

    @torch.no_grad()
    def decompress(self, c):
        dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        mats = self._mats(dev)
        n = int(c["n"])
        n1 = n - 1
        sink = c["sink"].to(dev)
        L, H, d = sink.shape[1], sink.shape[2], sink.shape[3]
        cos, sin = pca.rope_cos_sin(n, d, dev)
        lev = LEV.to(dev)
        K = torch.empty(L, n, H, d, dtype=torch.bfloat16, device=dev)
        V = torch.empty(L, n, H, d, dtype=torch.bfloat16, device=dev)
        K[:, 0], V[:, 0] = sink[0], sink[1]
        for b, layers in enumerate(self.blocks):
            for j in (0, 1):
                m = 2 * b + j
                M = mats[m]
                r = M["U"].shape[1]
                q = unpack2(c["codes"][m].to(dev), n1 * r).view(n1, r)
                x = ((lev[q] * M["sigma"]) @ M["U"].T) * M["scale"] + M["off"]
                x = x.view(n1, len(layers), H, d)
                for i, l in enumerate(layers):
                    if j == 0:
                        K[l, 1:] = pca.rope(x[:, i], cos[1:], sin[1:]).to(torch.bfloat16)
                    else:
                        V[l, 1:] = x[:, i].to(torch.bfloat16)
                del x, q
        return [(K[l].transpose(0, 1).unsqueeze(0).contiguous(), V[l].transpose(0, 1).unsqueeze(0).contiguous())
                for l in range(L)]
