"""N7b: per-KV-head-group representation interventions, applied to PREFILL KV only.

A group is a KV head index h (0..7) across all 32 layers. Qwen3-8B is GQA with 8 KV heads and head_dim 128,
so every tensor here is (1, 8, n, 128). Four degradations, each modelling a job a group might be doing:

  window25  group h attends only to the most recent 25% of positions      (local head)
  lowrank8  rank-8 SVD of group h's K and V                              (context head)
  bits2     per-token absmax symmetric 2-bit                             (compressible head)
  recon     group h replaced by ridge LS from the other 7 groups          (redundant head)

Nothing here selects tokens for any group but the one named: every other group passes through untouched, so
the measurement is a representation change, not a keep/allocation change.

Standalone use (stock harness, generation, one cell):
  KVH_N7B_GROUP=3 KVH_N7B_MODE=bits2 python harness.py solutions/n7b.py --lengths 16384 ...
The driver tools/n7b_run.py imports `intervene` and pays for one prefill per item instead of one per cell.
"""
import os

import torch

GROUPS = 8
MODES = ("window25", "lowrank8", "bits2", "recon")
KEEP_FRAC = 0.25
RANK = 8
BITS = 2
RIDGE = 1e-3

# Bytes stored for group h under each mode, per (n tokens, 128 dims, K and V):
#   bf16 = n*128*2*2.  Returned as a multiple of that.
def byte_cost(mode, n, group_bytes=None):
    g = group_bytes if group_bytes is not None else n * 128 * 2 * 2
    if mode == "identity":
        return 1.0, 0
    if mode == "window25":
        keep = max(1, int(n * KEEP_FRAC))
        return (keep * 128 * 2 * 2 + n / 8) / g, 0
    if mode == "lowrank8":
        return (n * RANK * 2 + RANK * 128 * 2) / g, 0
    if mode == "bits2":
        return (n * 128 * BITS / 8) / g, 0
    if mode == "recon":
        # one 7x1 block of 128x128 bf16 matrices per layer per kind, shared across layers, so it is amortised
        # over the layers to stay in the same unit as `g`
        per_item = recon_bytes((group,)) / 36
        return per_item / g, 0.0
    raise ValueError(mode)


def _rank_k(x, r):
    """Rank-r approximation of x (n, d) in float32, returned in x's dtype."""
    xf = x.float()
    u, s, vh = torch.linalg.svd(xf, full_matrices=False)
    return ((u[:, :r] * s[:r]) @ vh[:r]).to(x.dtype)


def _bits2(x):
    """Per-token (per-row) absmax symmetric 2-bit."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 1.5  # levels +-0.5, +-1.5
    q = torch.round(xf / scale).clamp(-2, 1)                          # 2-bit signed, level -2..1
    return (q * scale).to(x.dtype)


def _recon(kv, h):
    """Replace group h by its ridge least-squares prediction from the other 7 groups, per layer and kind."""
    out = []
    for k, v in kv:
        pair = []
        for t in (k, v):
            xh = t[0, h].float()                                  # (n, 128)
            other = [j for j in range(t.shape[1]) if j != h]
            xo = t[0, other].permute(1, 0, 2).reshape(t.shape[2], -1).float()   # (n, 7*128)
            g = xo.T @ xo
            g += RIDGE * g.diagonal().mean().clamp_min(1e-8) * torch.eye(g.shape[0], device=g.device, dtype=g.dtype)
            w = torch.linalg.solve(g, xo.T @ xh)                  # (7*128, 128)
            pred = (xo @ w).to(t.dtype)
            nt = t.clone()
            nt[0, h] = pred
            pair.append(nt)
        out.append((pair[0], pair[1]))
    return out


def _source(t, groups):
    """(n, m*128) float32 source matrix: every group not in `groups`, token-major.

    permute before the reshape: the layout is [group, token, dim], so a straight (n, -1) reshape would
    interleave tokens and groups and the solve would fit garbage.
    """
    drop = set(groups)
    keep = [j for j in range(t.shape[1]) if j not in drop]
    return t[0, keep].permute(1, 0, 2).reshape(t.shape[2], -1).float()


def fit_groups(kv, groups, rank=None):
    """Ridge predictors for `groups` from the other groups: one (m*128, k*128) float32 matrix per layer, per kind.

    Returned as a list per layer of (W_k, W_v), so the same matrix can be applied to another item's KV, and so
    `rank` can truncate it: a rank-64 matrix is 9.44 MB for k=3 against 35.39 MB at bf16 full rank, which is
    the difference between a matrix that fits in assets.pt and one that does not.
    """
    groups = sorted(set(groups))
    out = []
    for k, v in kv:
        pair = []
        for t in (k, v):
            xo = _source(t, groups)
            xt = torch.stack([t[0, h].float() for h in groups]).permute(1, 0, 2).reshape(t.shape[2], -1)
            g = xo.T @ xo
            g += RIDGE * g.diagonal().mean().clamp_min(1e-8) * torch.eye(g.shape[0], device=g.device, dtype=g.dtype)
            w = torch.linalg.solve(g, xo.T @ xt)
            if rank is not None and rank < min(w.shape):
                u, s, vh = torch.linalg.svd(w, full_matrices=False)
                w = (u[:, :rank] * s[:rank]) @ vh[:rank]
            pair.append(w)
        out.append((pair[0], pair[1]))
    return out


def apply_groups(kv, groups, ws):
    """Replace each group in `groups` by `ws[layer]` applied to the remaining groups. Every other group is copied."""
    groups = sorted(set(groups))
    out = []
    for (k, v), (wk, wv) in zip(kv, ws):
        pair = []
        for t, w in ((k, wk), (v, wv)):
            pred = (_source(t, groups) @ w).reshape(t.shape[2], len(groups), 128)
            nt = t.clone()
            for i, h in enumerate(groups):
                nt[0, h] = pred[:, i].to(t.dtype)
            pair.append(nt)
        out.append((pair[0], pair[1]))
    return out


def recon_bytes(groups, rank=None, bytes_per=2):
    """Bytes one predictor set costs: per layer per kind, (m*128)x(k*128) at `bytes_per` bytes per value.

    A rank-r matrix is stored as its two factors, (m*128, r) and (r, k*128), which is what `fit_groups(rank=r)`
    produces. Layers are the model's 36 (the harness's `orig` is n*8*128*2*36*2), not 32.
    """
    groups = sorted(set(groups))
    m, k, layers = 8 - len(groups), len(groups), 36
    if rank is None:
        per = m * 128 * k * 128 * bytes_per
    else:
        per = (m * 128 * rank + rank * k * 128) * bytes_per
    return per * layers * 2


def _recon_groups(kv, groups):
    """Replace each group in `groups` by its ridge least-squares prediction from all the OTHER groups."""
    return apply_groups(kv, groups, fit_groups(kv, groups))


def intervene_groups(kv, groups, mode="recon"):
    """Drop several groups at once. Only `recon` is defined for a set: the others are single-group probes."""
    if mode != "recon":
        raise ValueError("only recon is defined for a set of groups")
    return _recon_groups(kv, groups), None


def intervene(kv, group, mode):
    """Return (kv, mask). kv is a list of (k, v) per layer, each (1, 8, n, 128).

    mask is None or a (1, 8, n) bool tensor for the decode attention (group `group` only).
    """
    if mode == "identity":
        return kv, None
    if not 0 <= group < GROUPS:
        raise ValueError(f"group must be 0..{GROUPS - 1}")
    if mode == "recon":
        return _recon(kv, group), None
    out, n = [], kv[0][0].shape[2]
    for k, v in kv:
        kk, vv = k.clone(), v.clone()
        if mode == "lowrank8":
            kk[0, group] = _rank_k(kk[0, group], RANK)
            vv[0, group] = _rank_k(vv[0, group], RANK)
        elif mode == "bits2":
            kk[0, group] = _bits2(kk[0, group])
            vv[0, group] = _bits2(vv[0, group])
        elif mode == "window25":
            pass  # the mask carries this one; storing nothing is what makes it cheap
        else:
            raise ValueError(mode)
        out.append((kk, vv))
    mask = None
    if mode == "window25":
        keep = max(1, int(n * KEEP_FRAC))
        mask = torch.ones(1, GROUPS, n, dtype=torch.bool, device=kv[0][0].device)
        mask[:, group, :n - keep] = False  # every other group keeps full attention
    return out, mask


class KVCompressor:
    """Env-driven single cell, so a cell can also be run through the stock harness for validation."""

    def __init__(self, model, tokenizer):
        self.group = int(os.environ.get("KVH_N7B_GROUP", "0"))
        self.mode = os.environ.get("KVH_N7B_MODE", "identity")
        if self.mode not in MODES and self.mode != "identity":
            raise ValueError(f"KVH_N7B_MODE must be one of {MODES + ('identity',)}")
        self.query_window = 0

    def compress(self, kv, queries, info):
        out, mask = intervene([(k, v) for k, v in kv], self.group, self.mode)
        return [e if mask is None else (e[0], e[1], mask.clone()) for e in out]

    def decompress(self, compressed):
        return compressed
