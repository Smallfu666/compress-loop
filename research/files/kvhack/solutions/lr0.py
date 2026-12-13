"""Fixed-basis low-rank gate: standardize each layer's K/V, project onto one shared basis, restore.

Nothing is quantized and nothing is entropy-coded, so the score difference from identity is the
projection error alone.  The basis comes from tools/fit_basis.py.

Env: KVH_BASIS (.pt), KVH_RANK, KVH_OWN=1 (fit the basis on this item's own rows, an upper bound),
KVH_KNORM (1: restore each layer/head's centered key RMS; 2: every key back to its head's mean norm), KVH_PATCH (percent of tokens stored verbatim),
KVH_HEAD / KVH_TAIL (first / last tokens stored verbatim and left out of the statistics),
KVH_BQ (bits per basis entry, 0 = fp16; the rounded basis is re-orthonormalized),
KVH_CQ (coefficient step as a fraction of the RMS coefficient spread, 0 = bf16 coefficients),
KVH_PASS=1 (control: no projection), KVH_LOG (jsonl of per-item kept energy and coefficient entropy).
"""
import json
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
        env = os.environ.get
        self.own = env("KVH_OWN", "0") == "1"
        self.knorm = int(env("KVH_KNORM", "0"))  # 1: one gain per head; 2: every key back to its head's norm
        self.passthrough = env("KVH_PASS", "0") == "1"
        self.patch = float(env("KVH_PATCH", "0"))
        self.head, self.tail = int(env("KVH_HEAD", "4")), int(env("KVH_TAIL", "0"))
        self.bq, self.cq = int(env("KVH_BQ", "0")), float(env("KVH_CQ", "0"))
        self.log = env("KVH_LOG", "")
        self.rank = int(env("KVH_RANK", "2800"))
        self.basis = None
        if model is not None:
            cfg = model.config
            theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]
            assert float(theta) == THETA, theta
        if not (self.own or self.passthrough):
            path = env("KVH_BASIS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
            self.basis = torch.load(path, map_location="cpu")["basis"]
            self.rank = min(self.rank, self.basis.shape[1])
        self._b = None

    def _device_basis(self, dev):
        if self._b is None or self._b.device != dev:
            b = self.basis[:, :self.rank].to(dev).float()
            if self.bq:
                # What an assets.pt of that precision could hold: one scale per direction, then symmetric rounding.
                lim = 2 ** (self.bq - 1) - 1
                sc = b.abs().amax(0, keepdim=True) / lim if self.bq >= 8 else 2.5 * b.std(0, keepdim=True) / lim
                b, _ = torch.linalg.qr((b / sc).round().clamp(-lim, lim) * sc)
            self._b = b.contiguous()
        return self._b

    def _std(self, K, V, cos, sin, body):
        # One layer of the cache -> the standardized joined block, plus what restoration needs.
        # Everything here is [tokens, heads, dim] so that the position axis is the one RoPE rotates.
        k = rope(K[0].float().transpose(0, 1), cos, sin, inverse=True)
        v = V[0].float().transpose(0, 1)
        mk, mv = k[body].mean(0), v[body].mean(0)  # [heads, dim], over the tokens that are not stored verbatim
        kn = None
        if self.knorm == 2:  # Qwen3 normalizes each head's key before RoPE, so the raw norm is nearly constant
            kn = k[body].norm(dim=-1).mean(0)
        k, v = k - mk, v - mv
        rk = k[body].pow(2).mean().sqrt().clamp_min(1e-8)  # one scalar per layer and vector kind
        rv = v[body].pow(2).mean().sqrt().clamp_min(1e-8)
        if self.knorm != 2:
            kn = k[body].pow(2).mean(0).sum(-1).sqrt()  # per head: RMS norm of the centered key
        hd = k.shape[1] * k.shape[2]
        blk = torch.cat([(k / rk).reshape(-1, hd), (v / rv).reshape(-1, hd)], 1)
        return blk, mk, rk, mv, rv, kn

    @torch.no_grad()
    def compress(self, kv, queries, info):
        L, H, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[3]
        n, dev = kv[0][0].shape[2], kv[0][0].device
        hd, D, r = H * d, 2 * L * H * d, self.rank
        body = slice(min(self.head, n - 1), max(n - self.tail, min(self.head, n - 1) + 1))
        cos, sin = rope_cos_sin(n, d, dev)
        fixed = not (self.own or self.passthrough)
        b = self._device_basis(dev) if fixed else None
        x = None if fixed else torch.empty(n, D, dtype=torch.float16, device=dev)
        coef = torch.zeros(n, r, dtype=torch.float32, device=dev) if fixed else None
        mk, mv, rk, rv, kn = [], [], [], [], []
        for l, (K, V) in enumerate(kv):
            blk, a, ra, c, rc, g = self._std(K, V, cos, sin, body)
            mk.append(a.bfloat16())
            mv.append(c.bfloat16())
            rk.append(ra)
            rv.append(rc)
            kn.append(g)
            if fixed:
                coef += blk @ b[l * 2 * hd:(l + 1) * 2 * hd]
            else:
                x[:, l * 2 * hd:(l + 1) * 2 * hd] = blk.half()
        out = dict(mk=torch.stack(mk), mv=torch.stack(mv), rk=torch.stack(rk), rv=torch.stack(rv),
                   layers=L, heads=H, dim=d, n=n)
        if self.passthrough:
            out["x"] = x.bfloat16()
            return out
        if self.own:
            r = min(r, body.stop - body.start)
            bf, _ = rsvd(x[body], r)
            coef = _rows(x, bf, 4096)
            b = bf
            out["basis"] = bf.half()
        rec_coef, bits = coef, 16.0
        if self.cq > 0:
            step = self.cq * coef[body].pow(2).mean().sqrt()
            q = (coef / step).round().clamp(-32767, 32767)
            out["q"], out["step"] = q.to(torch.int16), step
            rec_coef = q * step
            _, cnt = q[body].unique(return_counts=True)
            pr = cnt.double() / cnt.sum()
            bits = float(-(pr * pr.log2()).sum())  # one shared frequency table for the whole item
        else:
            out["coef"] = coef.bfloat16()
        if self.knorm:
            out["kn"], out["knorm"] = torch.stack(kn), self.knorm
        err = torch.zeros(n, device=dev)
        res, tot = torch.zeros(2, L, device=dev), torch.zeros(2, L, device=dev)
        for l, (K, V) in enumerate(kv):
            blk, *_ = self._std(K, V, cos, sin, body)
            e = (blk - rec_coef @ b[l * 2 * hd:(l + 1) * 2 * hd].T).pow(2)
            err += e.sum(1)
            for j in (0, 1):
                res[j, l] = e[body, j * hd:(j + 1) * hd].sum()
                tot[j, l] = blk[body, j * hd:(j + 1) * hd].pow(2).sum()
        idx = torch.cat([torch.arange(body.start, device=dev), torch.arange(body.stop, n, device=dev)])
        if self.patch > 0:
            e = err.clone()
            e[idx] = -1
            idx = torch.cat([idx, e.topk(max(1, int(round(self.patch * n / 100.0)))).indices]).sort().values
        if idx.numel():
            out["patch"] = dict(idx=idx, k=torch.stack([K[0][:, idx] for K, V in kv]),
                                v=torch.stack([V[0][:, idx] for K, V in kv]))
        if self.log:
            kept = 1 - res.sum(1) / tot.sum(1)
            with open(self.log, "a") as f:
                f.write(json.dumps(dict(n=n, rank=r, kept_k=float(kept[0]), kept_v=float(kept[1]),
                                        kept_layer=(1 - res / tot).tolist(), coef_bits=bits,
                                        patched=int(idx.numel()))) + "\n")
        return out

    @torch.no_grad()
    def decompress(self, c):
        L, H, d, n = c["layers"], c["heads"], c["dim"], c["n"]
        dev, hd = c["rk"].device, c["heads"] * c["dim"]
        if "x" not in c:
            coef = c["q"].float() * c["step"] if "q" in c else c["coef"].float()
            b = c["basis"].float() if "basis" in c else self._device_basis(dev)
        cos, sin = rope_cos_sin(n, d, dev)
        out = []
        for l in range(L):
            s = slice(l * 2 * hd, (l + 1) * 2 * hd)
            blk = c["x"][:, s].float() if "x" in c else coef @ b[s].T
            mk, mv = c["mk"][l].float(), c["mv"][l].float()
            k = blk[:, :hd].reshape(n, H, d) * c["rk"][l]
            v = blk[:, hd:].reshape(n, H, d) * c["rv"][l] + mv
            if c.get("knorm") == 1:
                k = k * (c["kn"][l] / k.pow(2).mean(0).sum(-1).sqrt().clamp_min(1e-6))[:, None]
            k = k + mk
            if c.get("knorm") == 2:
                k = k * (c["kn"][l] / k.norm(dim=-1).clamp_min(1e-6))[..., None]
            out.append([rope(k, cos, sin).transpose(0, 1)[None].bfloat16(),
                        v.transpose(0, 1)[None].bfloat16()])
        if "patch" in c:
            p = c["patch"]
            for l in range(L):
                out[l][0][0, :, p["idx"]] = p["k"][l]  # the original post-RoPE values, so no rounding
                out[l][1][0, :, p["idx"]] = p["v"][l]
        return [tuple(e) for e in out]
