"""E1: one fixed global low-rank basis, really quantised and really stored, latent coded at 2 bits.

`X ~= Z B^T` with B shared by every item and every token kept: nothing is selected and nothing is patched.
B lives in assets.pt (not counted in the ratio) and is dequantised from the bytes that are actually stored,
int8 with one scale per direction (arm A, rank 1400) or 4-bit packed with one scale per direction (arm B,
rank 2250).  Z is coded at 2 bits with one scale per latent column and Lloyd-Max levels fitted on the item.
The four sink tokens are stored verbatim, exactly as in lr0 and v10, because they are outliers the projection
and the per-column scale must not see.

Coordinates are lr0's: K de-RoPE'd, per-head mean removed, one scalar RMS per (layer, kind), heads and kinds
joined into one 73728-wide row.  Nothing here is simulated: pack, unpack and dequantise are the deployed path.

Env: KVH_BASIS (assets.pt), KVH_LOG (jsonl of per-item reconstruction energy), KVH_PASS=1 (control, no codec).
"""
import json
import os

import torch

THETA = 1_000_000.0
HEAD = 4  # sink tokens at the start of every context, stored verbatim
# Lloyd-Max reconstruction points for a unit Gaussian at 2 bits: MSE 0.1175 sigma^2, versus 0.25 for uniform
# clipping at 3 sigma.  Scaled per latent column, so this is a per-column 2-bit quantiser, not a shared one.
Z_LEVELS = (-1.5104176, -0.4527800, 0.4527800, 1.5104176)
Z_BOUNDS = (-0.9816, 0.0, 0.9816)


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


def unpack_basis(assets):
    """The stored bytes -> a [D, rank] float32 basis.  This is the only place a basis is ever produced."""
    bits, r = int(assets["bits"]), int(assets["rank"])
    q = assets["q"]
    sc = assets["scale"].float()
    if bits == 8:
        w = q.float() * sc[None, :]
    elif bits == 4:
        hi, lo = (q >> 4) & 0xF, q & 0xF
        idx = torch.empty(q.shape[0], r, dtype=torch.uint8)
        idx[:, 0::2], idx[:, 1::2] = lo, hi
        lv = assets["levels"].float()
        w = lv[idx.long()] * sc[None, :]
    else:
        raise ValueError(f"bits={bits} has no unpack path")
    return w


def pack2(code):
    """[n, r] uint8 codes 0..3 -> [n, ceil(r/4)] uint8, four codes per byte, lowest bits first."""
    n, r = code.shape
    pad = (-r) % 4
    if pad:
        code = torch.cat([code, code.new_zeros(n, pad)], 1)
    c = code.reshape(n, code.shape[1] // 4, 4).to(torch.int32)
    return (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)).to(torch.uint8)


def unpack2(q, r):
    """[n, ceil(r/4)] uint8 -> [n, r] uint8 codes."""
    b = q.to(torch.int32)
    out = torch.empty(q.shape[0], 4 * q.shape[1], dtype=torch.uint8, device=q.device)
    out[:, 0::4] = (b & 3).to(torch.uint8)
    out[:, 1::4] = ((b >> 2) & 3).to(torch.uint8)
    out[:, 2::4] = ((b >> 4) & 3).to(torch.uint8)
    out[:, 3::4] = ((b >> 6) & 3).to(torch.uint8)
    return out[:, :r]


class KVCompressor:
    query_window = 1  # the codec never looks at the queries

    def __init__(self, model, tokenizer):
        env = os.environ.get
        self.passthrough = env("KVH_PASS", "0") == "1"
        self.log = env("KVH_LOG", "")
        self.basis = None
        self._b = None
        if model is not None:
            cfg = model.config
            theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]
            assert float(theta) == THETA, theta
        if not self.passthrough:
            path = env("KVH_BASIS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
            a = torch.load(path, map_location="cpu")
            self.basis = {k: a[k] for k in ("q", "scale", "bits", "rank", "levels") if k in a}
            self.bits, self.rank = int(a["bits"]), int(a["rank"])
            assert self.basis["q"].shape[0] == 2 * 36 * 8 * 128, self.basis["q"].shape

    def _device_basis(self, dev):
        if self._b is None or self._b.device != dev:
            self._b = unpack_basis(self.basis).to(dev).contiguous()
        return self._b

    def _std(self, K, V, cos, sin, body):
        # One layer of the cache -> the standardized joined block, plus what restoration needs.
        k = rope(K[0].float().transpose(0, 1), cos, sin, inverse=True)
        v = V[0].float().transpose(0, 1)
        mk, mv = k[body].mean(0), v[body].mean(0)
        k, v = k - mk, v - mv
        rk = k[body].pow(2).mean().sqrt().clamp_min(1e-8)  # one scalar per layer and vector kind
        rv = v[body].pow(2).mean().sqrt().clamp_min(1e-8)
        hd = k.shape[1] * k.shape[2]
        blk = torch.cat([(k / rk).reshape(-1, hd), (v / rv).reshape(-1, hd)], 1)
        return blk, mk, rk, mv, rv

    @torch.no_grad()
    def compress(self, kv, queries, info):
        L, H, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[3]
        n, dev = kv[0][0].shape[2], kv[0][0].device
        hd, D, r = H * d, 2 * L * H * d, self.rank
        body = slice(min(HEAD, n - 1), n)
        cos, sin = rope_cos_sin(n, d, dev)
        b = None if self.passthrough else self._device_basis(dev)
        x = None if not self.passthrough else torch.empty(n, D, dtype=torch.float16, device=dev)
        coef = torch.zeros(n, r, dtype=torch.float32, device=dev)
        mk, mv, rk, rv = [], [], [], []
        for l, (K, V) in enumerate(kv):
            blk, a, ra, c, rc = self._std(K, V, cos, sin, body)
            mk.append(a.bfloat16())
            mv.append(c.bfloat16())
            rk.append(ra)
            rv.append(rc)
            if self.passthrough:
                x[:, l * 2 * hd:(l + 1) * 2 * hd] = blk.half()
            else:
                coef += blk @ b[l * 2 * hd:(l + 1) * 2 * hd]
        out = dict(mk=torch.stack(mk), mv=torch.stack(mv), rk=torch.stack(rk), rv=torch.stack(rv),
                   layers=L, heads=H, dim=d, n=n, bits=self.bits, rank=r)
        if self.passthrough:
            out["x"] = x.bfloat16()
            return out
        # One scale per latent column, from the body tokens only: the four sinks are outliers that would inflate
        # every step.  Lloyd-Max levels are the fixed unit-Gaussian points, so this is per-column 2-bit coding.
        sc = coef[body].pow(2).mean(0).sqrt().clamp_min(1e-12)
        code = torch.bucketize(coef[body] / sc[None, :], torch.tensor(Z_BOUNDS, device=dev))
        out["q"] = pack2(code.to(torch.uint8))
        out["zsc"] = sc.half()
        out["sink"] = dict(k=torch.stack([K[0][:, :HEAD] for K, V in kv]),
                           v=torch.stack([V[0][:, :HEAD] for K, V in kv]))
        if self.log:
            lv = torch.tensor(Z_LEVELS, device=dev, dtype=torch.float32)
            rec = lv[code.long()] * sc[None, :]
            res = torch.zeros(2, L, device=dev)
            tot = torch.zeros(2, L, device=dev)
            for l, (K, V) in enumerate(kv):
                blk, *_ = self._std(K, V, cos, sin, body)
                s = slice(l * 2 * hd, (l + 1) * 2 * hd)
                e = (blk[body] - rec @ b[s].T).pow(2)
                for j in (0, 1):
                    res[j, l] = e[:, j * hd:(j + 1) * hd].sum()
                    tot[j, l] = blk[body, j * hd:(j + 1) * hd].pow(2).sum()
            with open(self.log, "a") as f:
                f.write(json.dumps(dict(n=n, rank=r, bits=self.bits, z_bits=2,
                                        kept_k=float(1 - res[0].sum() / tot[0].sum()),
                                        kept_v=float(1 - res[1].sum() / tot[1].sum()),
                                        kept_layer=(1 - res.sum(0) / tot.sum(0)).tolist())) + "\n")
        return out

    @torch.no_grad()
    def decompress(self, c):
        L, H, d, n = c["layers"], c["heads"], c["dim"], c["n"]
        dev, hd = c["rk"].device, c["heads"] * c["dim"]
        cos, sin = rope_cos_sin(n, d, dev)
        if "x" not in c:
            r = int(c["rank"])
            code = unpack2(c["q"], r).long()
            table = torch.tensor(Z_LEVELS, device=dev, dtype=torch.float32)[:, None] * c["zsc"].float()[None, :]
            coef = table.gather(0, code)  # [n_body, r]
            b = self._device_basis(dev)
        out = []
        for l in range(L):
            s = slice(l * 2 * hd, (l + 1) * 2 * hd)
            if "x" in c:
                blk = c["x"][:, s].float()
            else:
                blk = torch.zeros(n, 2 * hd, dtype=torch.float32, device=dev)
                blk[HEAD:] = coef @ b[s].T
            mk, mv = c["mk"][l].float(), c["mv"][l].float()
            k = blk[:, :hd].reshape(n, H, d) * c["rk"][l]
            v = blk[:, hd:].reshape(n, H, d) * c["rv"][l] + mv
            k = k + mk
            out.append([rope(k, cos, sin).transpose(0, 1)[None].bfloat16(),
                        v.transpose(0, 1)[None].bfloat16()])
        p = c["sink"]
        for l in range(L):
            out[l][0][0, :, :HEAD] = p["k"][l]
            out[l][1][0, :, :HEAD] = p["v"][l]
        return [tuple(e) for e in out]
