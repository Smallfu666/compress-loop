"""Fixed-basis low-rank gate: standardize each layer's K/V, project onto one shared basis, restore.

Nothing is quantized and nothing is entropy-coded, so the score difference from identity is the
projection error alone.  The basis comes from tools/fit_basis.py.

Env: KVH_BASIS (.pt), KVH_RANK, KVH_OWN=1 (fit the basis on this item's own rows, an upper bound),
KVH_KNORM=1 (restore each layer/head's key RMS norm), KVH_PATCH (percent of tokens stored verbatim).
"""
import os

import torch

THETA = 1_000_000.0


def rope_cos_sin(n, dim, device):
    # [n, 1, dim/2], to broadcast against a [n, heads, dim/2] half whose first axis is the position
    inv = THETA ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    ang = torch.arange(n, dtype=torch.float32, device=device)[:, None] * inv[None, :]
    return ang.cos()[:, None], ang.sin()[:, None]


def rope(x, cos, sin, inverse=False):
    # Halves, not interleaved pairs: Qwen3 uses rotate_half with duplicated frequencies.
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    if inverse:  # undo x -> x*cos + rotate_half(x)*sin
        return torch.cat([a * cos + b * sin, b * cos - a * sin], -1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


def _rows(x, y, rows):
    # x [n, d] fp16 @ y [d, k] fp32, chunked so x is never upcast as a whole
    out = torch.empty(x.shape[0], y.shape[1], dtype=torch.float32, device=x.device)
    for a in range(0, x.shape[0], rows):
        out[a:a + rows] = x[a:a + rows].float() @ y
    return out


def _cols(x, y, rows):
    # x [n, d]^T @ y [n, k] -> [d, k] fp32, chunked over the rows of x
    out = torch.zeros(x.shape[1], y.shape[1], dtype=torch.float32, device=x.device)
    for a in range(0, x.shape[0], rows):
        out += x[a:a + rows].float().T @ y[a:a + rows]
    return out


def rsvd(x, k, iters=2, seed=0, rows=4096, oversample=10):
    """Randomized SVD of x [n, d] (fp16) -> basis [d, k] fp32 (strongest first), singular values."""
    n, d = x.shape
    k = min(k, n, d)
    kk = min(k + oversample, n, d)  # the extra directions absorb the noise the power iterations do not remove
    g = torch.Generator().manual_seed(seed)
    om = torch.randn(d, kk, generator=g).to(x.device)
    y = _rows(x, om, rows)
    for _ in range(iters):
        y = _rows(x, _cols(x, y, rows), rows)
    q, _ = torch.linalg.qr(y)
    b = torch.zeros(kk, d, dtype=torch.float32, device=x.device)
    for a in range(0, n, rows):
        b += q[a:a + rows].T @ x[a:a + rows].float()
    # Transposed on purpose: the tall layout is the one cuSOLVER's fast driver accepts.
    u, s, _ = torch.linalg.svd(b.T, full_matrices=False)
    return u[:, :k].contiguous(), s[:k]


class KVCompressor:
    query_window = 1  # the codec never looks at the queries

    def __init__(self, model, tokenizer):
        path = os.environ.get("KVH_BASIS") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "assets.pt")
        obj = torch.load(path, map_location="cpu")
        self.basis = obj["basis"].float()  # [layers*2*heads*dim, rank], layer-major: K block then V block
        self.layers, self.heads, self.dim = int(obj["layers"]), int(obj["heads"]), int(obj["dim"])
        self.rank = min(int(os.environ.get("KVH_RANK", "2800")), self.basis.shape[1])
        self.own = os.environ.get("KVH_OWN", "0") == "1"
        self.knorm = os.environ.get("KVH_KNORM", "0") == "1"
        self.patch = float(os.environ.get("KVH_PATCH", "0"))
        self._b = None

    def _device_basis(self, dev):
        if self._b is None or self._b.device != dev:
            self._b = self.basis.to(dev)
        return self._b

    def _std(self, K, V, cos, sin):
        # One layer of the cache -> the standardized joined block, plus what restoration needs.
        # Everything here is [tokens, heads, dim] so that the position axis is the one RoPE rotates.
        k = rope(K[0].float().transpose(0, 1), cos, sin, inverse=True)
        v = V[0].float().transpose(0, 1)
        mk, mv = k.mean(0), v.mean(0)  # [heads, dim], the per-segment mean over tokens
        k, v = k - mk, v - mv
        rk = k.pow(2).mean().sqrt().clamp_min(1e-8)  # one scalar per layer and vector kind
        rv = v.pow(2).mean().sqrt().clamp_min(1e-8)
        kn = k.pow(2).mean(0).sum(-1).sqrt()  # per head: RMS norm of the centered key
        hd = k.shape[1] * k.shape[2]
        blk = torch.cat([(k / rk).reshape(-1, hd), (v / rv).reshape(-1, hd)], 1)
        return blk, mk, rk, mv, rv, kn

    @torch.no_grad()
    def compress(self, kv, queries, info):
        L, H, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[3]
        n, dev = kv[0][0].shape[2], kv[0][0].device
        hd, D, r = H * d, 2 * L * H * d, self.rank
        cos, sin = rope_cos_sin(n, d, dev)
        b = None if self.own else self._device_basis(dev)[:, :r]
        x = torch.empty(n, D, dtype=torch.float16, device=dev) if self.own else None
        coef = None if self.own else torch.zeros(n, r, dtype=torch.float32, device=dev)
        mk, mv, rk, rv, kn = [], [], [], [], []
        for l, (K, V) in enumerate(kv):
            blk, a, ra, c, rc, g = self._std(K, V, cos, sin)
            mk.append(a)
            mv.append(c)
            rk.append(ra)
            rv.append(rc)
            kn.append(g)
            if self.own:
                x[:, l * 2 * hd:(l + 1) * 2 * hd] = blk.half()
            else:
                coef += blk @ b[l * 2 * hd:(l + 1) * 2 * hd]
        if self.own:
            bf, _ = rsvd(x, r)
            coef = _rows(x, bf, 4096)
            b = bf.half()
        out = dict(coef=coef.bfloat16(), mk=torch.stack(mk), mv=torch.stack(mv),
                   rk=torch.stack(rk), rv=torch.stack(rv), rank=r, layers=L, heads=H, dim=d)
        if self.knorm:
            out["kn"] = torch.stack(kn)
        if self.own:
            out["basis"] = b
        if self.patch > 0:
            cf, bb = out["coef"].float(), b.float()
            err = torch.zeros(n, device=dev)
            for l, (K, V) in enumerate(kv):
                blk, *_ = self._std(K, V, cos, sin)
                rec = cf @ bb[l * 2 * hd:(l + 1) * 2 * hd].T
                err += (blk - rec).pow(2).sum(1)
            idx = err.topk(max(1, int(round(self.patch * n / 100.0)))).indices.sort().values
            out["patch"] = dict(idx=idx, k=torch.stack([K[0][:, idx] for K, V in kv]),
                                v=torch.stack([V[0][:, idx] for K, V in kv]))
        return out

    @torch.no_grad()
    def decompress(self, c):
        L, H, d = c["layers"], c["heads"], c["dim"]
        n, r = c["coef"].shape
        dev, hd = c["coef"].device, c["heads"] * c["dim"]
        b = (c["basis"].float() if "basis" in c else self._device_basis(dev))[:, :r].contiguous()
        coef = c["coef"].float()
        cos, sin = rope_cos_sin(n, d, dev)
        out = []
        for l in range(L):
            blk = coef @ b[l * 2 * hd:(l + 1) * 2 * hd].T  # [n, 2*hd] fp32
            k = blk[:, :hd].reshape(n, H, d) * c["rk"][l] + c["mk"][l]
            v = blk[:, hd:].reshape(n, H, d) * c["rv"][l] + c["mv"][l]
            if "kn" in c:
                k = k - c["mk"][l]
                k = k * (c["kn"][l] / k.pow(2).mean(0).sum(-1).sqrt().clamp_min(1e-6))[:, None] + c["mk"][l]
            out.append([rope(k, cos, sin).transpose(0, 1)[None].bfloat16(),
                        v.transpose(0, 1)[None].bfloat16()])
        if "patch" in c:
            p = c["patch"]
            for l in range(L):
                out[l][0][0, :, p["idx"]] = p["k"][l]  # the original post-RoPE values, so no rounding
                out[l][1][0, :, p["idx"]] = p["v"][l]
        return [tuple(e) for e in out]
