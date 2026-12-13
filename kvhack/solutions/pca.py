"""pca: training-free cross-layer block PCA codec that keeps every token (#155 feasibility test, PiedPiperKV before healing).

Layers are split into blocks (default 2 x 18). Per block, separately for K and V, a token's vectors over the block's
layers x heads x dim (18 x 8 x 128 = 18,432) are concatenated. Keys are de-RoPEd first. Each (layer, head) slice is
standardised by a fixed shift / scale, centred by the fitted mean and projected onto the top-r principal components
fitted offline on non-panel text (tools/pca_fit.py). Coefficients are rounded at one uniform step f (in units of the
per-(layer, head) rms) and entropy-coded with the repo's rANS coder (tcoder), one adaptive table per component; a
component whose range exceeds 127 steps is split into a high part and a 6-bit low part. Token 0 (the attention sink)
is stored exactly in bf16. Decompress = basis . coefficients + mean, un-standardise, re-RoPE K at positions 0..n-1.
No token is dropped and no mask is used.

Env: KVH_PCA_ASSETS (assets .pt from tools/pca_fit.py), KVH_PCA_RK / KVH_PCA_RV (ranks per block, K / V),
KVH_PCA_F (step), KVH_PCA_FK / KVH_PCA_FV (per-kind step overrides), KVH_PCA_LOG (per-item jsonl diagnostics).
"""
import json
import math
import os
import sys

import torch

try:
    import tcoder
except ImportError:  # the judge loads this file by path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import tcoder

THETA = 1_000_000.0
GSTRIDE = 2048  # group ids per matrix part (component index < GSTRIDE); hi groups at 0.., lo groups at GSTRIDE..
LO_BITS = 6


def rope_cos_sin(n, dim, device):
    inv = THETA ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    ang = torch.arange(n, dtype=torch.float32, device=device)[:, None] * inv[None, :]
    return ang.cos()[:, None], ang.sin()[:, None]  # [n, 1, dim/2]


def rope(x, cos, sin, inverse=False):
    # x [n, heads, dim]; halves layout (Qwen3 rotate_half)
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    if inverse:
        return torch.cat([a * cos + b * sin, b * cos - a * sin], -1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


def block_matrix(kv, layers, j, cos, sin):
    """[n, len(layers)*H*d] fp32 for kind j (0 = K, de-RoPEd; 1 = V)."""
    cols = []
    for l in layers:
        x = kv[l][j][0].float().transpose(0, 1)  # [n, H, d], post-RoPE for K
        if j == 0:
            x = rope(x, cos, sin, inverse=True)
        cols.append(x.reshape(x.shape[0], -1))
    return torch.cat(cols, 1)


def entropy_bits(q):
    """Sum over columns of n * H(column) for an integer matrix q [n, r]."""
    if q.numel() == 0:
        return 0.0
    qq = (q - q.min(0).values).long()
    w = int(qq.max()) + 1
    r = q.shape[1]
    idx = qq + torch.arange(r, device=q.device)[None, :] * w
    c = torch.bincount(idx.flatten(), minlength=r * w).view(r, w).double()
    n = q.shape[0]
    p = c / n
    return float(-(c * torch.where(p > 0, p.log2(), torch.zeros_like(p))).sum())


def _modes(q):
    amax = q.abs().amax(0)
    return torch.where(amax == 0, 0, torch.where(amax <= 127, 1, 2)).to(torch.uint8)


def _streams(modes, n, m):
    """Group ids for matrix m's symbols, in coding order: mode-1 columns, then mode-2 hi columns, then mode-2 lo."""
    dev = modes.device
    idx = torch.arange(modes.numel(), device=dev)
    s1, s2 = idx[modes == 1], idx[modes == 2]
    base = m * 2 * GSTRIDE
    parts = [(base + s1)[:, None].expand(-1, n), (base + s2)[:, None].expand(-1, n),
             (base + GSTRIDE + s2)[:, None].expand(-1, n)]
    return s1, s2, torch.cat([p.reshape(-1) for p in parts])


class KVCompressor:
    def __init__(self, model, tokenizer):
        path = os.environ.get("KVH_PCA_ASSETS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pca_assets.pt"))
        a = torch.load(path, map_location="cpu", weights_only=True)
        self.blocks = [list(b) for b in a["blocks"]]
        self.rk = int(os.environ.get("KVH_PCA_RK", "512"))
        self.rv = int(os.environ.get("KVH_PCA_RV", "512"))
        f = float(os.environ.get("KVH_PCA_F", "1.0"))
        self.fk = float(os.environ.get("KVH_PCA_FK", f))
        self.fv = float(os.environ.get("KVH_PCA_FV", f))
        self.log = os.environ.get("KVH_PCA_LOG")
        self.mats = []  # per (block, kind): off [D], scale [D], U [D, r]
        for b in range(len(self.blocks)):
            for j in (0, 1):
                e = a["mats"][2 * b + j]
                r = self.rk if j == 0 else self.rv
                if r > e["U"].shape[1] or r > GSTRIDE:
                    raise ValueError(f"rank {r} exceeds the stored basis {e['U'].shape[1]}")
                self.mats.append({"off": e["off"].float(), "scale": e["scale"].float(),
                                  "U": e["U"][:, :r].contiguous()})
        self.ngroups = len(self.mats) * 2 * GSTRIDE
        self._dev_cache = None

    def _mats(self, dev):
        if self._dev_cache is None or self._dev_cache[0] != dev:
            self._dev_cache = (dev, [{k: v.to(dev).float() for k, v in m.items()} for m in self.mats])
        return self._dev_cache[1]

    @torch.no_grad()
    def compress(self, kv, queries, info):
        dev = kv[0][0].device
        L, H, n, d = len(kv), kv[0][0].shape[1], kv[0][0].shape[2], kv[0][0].shape[3]
        mats = self._mats(dev)
        cos, sin = rope_cos_sin(n, d, dev)
        sink = torch.stack([torch.stack([kv[l][j][0, :, 0] for l in range(L)]) for j in (0, 1)])  # [2, L, H, d] bf16
        n1 = n - 1
        syms, grps, modes = [], [], []
        diag = {"n": n, "mats": []}
        ent = 0.0
        for b, layers in enumerate(self.blocks):
            for j in (0, 1):
                m = 2 * b + j
                M = mats[m]
                step = self.fk if j == 0 else self.fv
                X = block_matrix([(K[:, :, 1:], V[:, :, 1:]) for K, V in kv], layers, j, cos[1:], sin[1:])
                Z = (X - M["off"]) / M["scale"]
                c = Z @ M["U"]
                q = torch.round(c / step).to(torch.int32)
                if self.log:
                    zh = (q.float() * step) @ M["U"].T
                    xh = zh * M["scale"] + M["off"]
                    diag["mats"].append({
                        "rel_raw": float((X - xh).pow(2).sum().sqrt() / X.pow(2).sum().sqrt()),
                        "rel_norm": float((Z - zh).pow(2).sum().sqrt() / Z.pow(2).sum().sqrt()),
                        "rel_trunc": float((Z - c @ M["U"].T).pow(2).sum().sqrt() / Z.pow(2).sum().sqrt()),
                        "bits": entropy_bits(q)})
                    ent += diag["mats"][-1]["bits"]
                    del zh, xh
                del X, Z, c
                md = _modes(q)
                s1, s2, g = _streams(md, n1, m)
                hi = torch.div(q[:, s2], 1 << LO_BITS, rounding_mode="floor")
                lo = q[:, s2] - (hi << LO_BITS)
                syms.append(torch.cat([q[:, s1].T.reshape(-1), hi.T.reshape(-1), lo.T.reshape(-1)]))
                grps.append(g)
                modes.append(md)
        sym = torch.cat(syms)
        grp = torch.cat(grps)
        rans = tcoder.encode(sym, grp, self.ngroups)
        obj = {"n": n, "steps": torch.tensor([self.fk, self.fv], dtype=torch.float32),
               "modes": torch.cat(modes).cpu(), "rans": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in rans.items()},
               "sink": sink.cpu()}
        if self.log:
            diag["ent_Bpt"] = ent / 8 / n
            diag["table_B"] = int(rans["freq"].numel() * 2)
            diag["esc"] = int(rans["esc"].numel())
            with open(self.log, "a") as fh:
                fh.write(json.dumps(diag) + "\n")
        return obj

    @torch.no_grad()
    def decompress(self, c):
        dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        mats = self._mats(dev)
        n = int(c["n"])
        n1 = n - 1
        fk, fv = [float(x) for x in c["steps"]]
        sink = c["sink"].to(dev)
        L, H, d = sink.shape[1], sink.shape[2], sink.shape[3]
        modes_all = c["modes"].to(dev)
        rs = [M["U"].shape[1] for M in mats]
        modes, grps, at = [], [], 0
        for m, r in enumerate(rs):
            md = modes_all[at:at + r]
            at += r
            s1, s2, g = _streams(md, n1, m)
            modes.append((s1, s2, g.numel()))
            grps.append(g)
        rans = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in c["rans"].items()}
        sym = tcoder.decode(rans, torch.cat(grps)).to(dev).to(torch.int32)
        cos, sin = rope_cos_sin(n, d, dev)
        K = torch.empty(L, n, H, d, dtype=torch.bfloat16, device=dev)
        V = torch.empty(L, n, H, d, dtype=torch.bfloat16, device=dev)
        K[:, 0] = sink[0]
        V[:, 0] = sink[1]
        pos = 0
        for b, layers in enumerate(self.blocks):
            for j in (0, 1):
                m = 2 * b + j
                M = mats[m]
                s1, s2, cnt = modes[m]
                seg = sym[pos:pos + cnt]
                pos += cnt
                q = torch.zeros(n1, rs[m], dtype=torch.int32, device=dev)
                a1, a2 = s1.numel() * n1, s2.numel() * n1
                q[:, s1] = seg[:a1].view(-1, n1).T
                hi = seg[a1:a1 + a2].view(-1, n1).T
                lo = seg[a1 + a2:a1 + 2 * a2].view(-1, n1).T
                q[:, s2] = (hi << LO_BITS) + lo
                step = fk if j == 0 else fv
                x = ((q.float() * step) @ M["U"].T) * M["scale"] + M["off"]
                x = x.view(n1, len(layers), H, d)
                for i, l in enumerate(layers):
                    xl = x[:, i]
                    if j == 0:
                        K[l, 1:] = rope(xl, cos[1:], sin[1:]).to(torch.bfloat16)
                    else:
                        V[l, 1:] = xl.to(torch.bfloat16)
                del x, q
        return [(K[l].transpose(0, 1).unsqueeze(0).contiguous(), V[l].transpose(0, 1).unsqueeze(0).contiguous())
                for l in range(L)]
