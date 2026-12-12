"""ds-r1b CPU probe: rate-distortion of cheap representations for the *dropped* rows.

No model, no P.  For every (layer, head) it rebuilds the codec's own normalised coordinates
(K de-RoPE'd, per-head mean removed, per-head scale) with the fitted per-head KLT basis, takes the
codec's own keep mask at KVH_KEEP (sink + tail forced, KVzap score replaced by a proxy), and asks:
for the rows the codec throws away, how much of their energy can B bytes/row buy back?

Usage:
  uv run --frozen python kvhack/tools/dsr1b_rd.py --kv <generic4k.pt> --klt <klt_v1.pt> --keep 0.10
"""
import argparse
import json
import math

import torch

THETA = 1_000_000.0
SINK, TAIL = 4, 128


def rope_cos_sin(n, dim):
    inv = THETA ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    ang = torch.arange(n, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos()[:, None], ang.sin()[:, None]


def derope(x, cos, sin):
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos + b * sin, b * cos - a * sin], -1)


def orthonormal(q, scale):
    B = q.float() * scale.float().unsqueeze(-2)
    flat = B.reshape(-1, B.shape[-2], B.shape[-1])
    out = torch.empty_like(flat)
    for i in range(flat.shape[0]):
        Q, R = torch.linalg.qr(flat[i].double())
        out[i] = Q.to(torch.float32) * torch.where(R.diagonal() < 0, -1.0, 1.0).to(torch.float32)
    return out.view(B.shape)


def quantise(basis):
    b = basis.float()
    scale = b.abs().amax(-2, keepdim=True).clamp_min(1e-30) / 127
    q = (b / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale.squeeze(-2)


def lm(nlev):
    """Lloyd-Max levels for a unit-variance Gaussian (fixed point on a fine grid)."""
    p = torch.linspace(-6, 6, 120001, dtype=torch.float64)
    w = torch.exp(-p * p / 2) / math.sqrt(2 * math.pi)
    cw, cp = torch.cumsum(w, 0), torch.cumsum(p * w, 0)
    lev = torch.erfinv(torch.linspace(-0.985, 0.985, nlev, dtype=torch.float64)) * 1.4142135623730951
    for _ in range(300):
        bnd = (lev[1:] + lev[:-1]) / 2
        idx = torch.searchsorted(p, bnd).clamp(1, p.numel() - 1)
        lo = torch.cat([torch.zeros(1, dtype=torch.long), idx])
        hi = torch.cat([idx, torch.tensor([p.numel()], dtype=torch.long)])
        mass = cw[hi - 1] - torch.where(lo == 0, torch.zeros_like(cw[lo]), cw[lo - 1])
        mom = cp[hi - 1] - torch.where(lo == 0, torch.zeros_like(cp[lo]), cp[lo - 1])
        lev = torch.where(mass > 1e-14, mom / mass.clamp_min(1e-300), lev)
    return lev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", required=True)
    ap.add_argument("--klt", required=True)
    ap.add_argument("--keep", type=float, default=0.10)
    ap.add_argument("--sel", default="norm", choices=("norm", "rand"))
    ap.add_argument("--layers", default="all")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    kv = torch.load(a.kv, map_location="cpu", weights_only=True)
    cache = kv["layers"]
    store = torch.load(a.klt, map_location="cpu", weights_only=True)
    basis, var = store["head_all"]
    q, scale = quantise(basis)
    B = orthonormal(q, scale)
    L = len(cache)
    Hs, n, d = cache[0][0].shape[1], cache[0][0].shape[2], cache[0][0].shape[3]
    lay = range(L) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    cos, sin = rope_cos_sin(n, d)
    nbody = n - SINK
    ntail = min(TAIL, nbody)

    sweep = [(1, 1), (1, 2), (2, 1), (2, 2), (4, 1), (4, 2), (4, 4), (8, 2), (8, 3), (16, 2), (16, 4), (32, 1)]
    levels = {b: lm(2 ** b) for b in (1, 2, 3, 4)}
    bound = {b: (levels[b][1:] + levels[b][:-1]) / 2 for b in levels}

    E = torch.zeros(2, dtype=torch.float64)
    Ekept = torch.zeros(2, dtype=torch.float64)
    Ekq = torch.zeros(2, dtype=torch.float64)
    err = {k: torch.zeros(2, dtype=torch.float64) for k in sweep}
    e_mean4 = torch.zeros(2, dtype=torch.float64)
    # ideal top-m energy fraction of the dropped rows: the ceiling of every m-coordinate representation
    spec = torch.zeros(2, 128, dtype=torch.float64)
    kspec = torch.zeros(2, 128, dtype=torch.float64)
    e_rank1 = torch.zeros(2, dtype=torch.float64)
    ndrop = nkept = 0
    step = (1.0, 1.5)
    gen = torch.Generator().manual_seed(0)

    for l in lay:
        K, V = cache[l][0][0], cache[l][1][0]  # [1, H, n, d]
        for j, raw_in in enumerate((K, V)):
            raw = raw_in.float().transpose(0, 1)
            if j == 0:
                raw = derope(raw, cos, sin)
            body = raw[SINK:]
            mu = body.mean(0)
            s = (body - mu).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
            xn = (body - mu) / s[None, :, None]
            if a.sel == "norm":
                score = xn.pow(2).sum(-1)
                score[nbody - ntail:] = float("inf")
            else:
                score = torch.rand(nbody, Hs, generator=gen)
                score[nbody - ntail:] = float("inf")
            flat = score.reshape(-1)
            m = max(int(round(a.keep * flat.numel())), Hs * ntail)
            keep = torch.zeros(flat.numel(), dtype=torch.bool)
            keep[flat.argsort(descending=True)[:m]] = True
            keep = keep.view(nbody, Hs)
            y = torch.zeros(nbody, Hs, d)
            for h in range(Hs):
                y[:, h] = xn[:, h] @ B[l, j, h].T
            yk, yd = y[keep], y[~keep]
            E[j] += yd.double().pow(2).sum()
            Ekept[j] += yk.double().pow(2).sum()
            dstep = step[j]
            live = (2 * ((var[l, j].float().clamp_min(1e-24).sqrt() / dstep).log2())).round() >= -4
            for h in range(Hs):
                if not keep[:, h].any():
                    continue
                yh = y[keep[:, h], h]
                qh = (yh / dstep).round().clamp(-32767, 32767) * dstep
                qh[:, ~live[h]] = 0
                Ekq[j] += (qh.double() - yh.double()).pow(2).sum()
            ndrop += yd.shape[0]
            nkept += yk.shape[0]
            if yd.shape[0] == 0:
                continue
            spec[j] += yd.double().pow(2).sum(0)
            kspec[j] += yk.double().pow(2).sum(0)
            mdd = yd.mean(0)
            e_rank1[j] += (yd.double() - mdd.double()).pow(2).sum()
            dirn = (mdd / mdd.norm().clamp_min(1e-9)).double()
            g = yd.double() @ dirn
            gmax = g.abs().max().clamp_min(1e-9)
            gq = (g / (gmax / 7)).round().clamp(-7, 7) * (gmax / 7)
            e_mean4[j] += (yd.double() - gq[:, None] * dirn[None, :]).pow(2).sum()
            sd = yd.std(0).clamp_min(1e-9)
            for (mm, bb) in sweep:
                lv, bd = levels[bb], bound[bb]
                c = (yd[:, :mm] / sd[:mm]).double()
                cq = lv[torch.bucketize(c, bd)]
                yq = torch.zeros(yd.shape[0], d, dtype=torch.float64)
                yq[:, :mm] = cq * sd[:mm].double()
                err[(mm, bb)][j] += (yd.double() - yq).pow(2).sum()

    out = dict(kv=a.kv.split("/")[-1], klt=a.klt.split("/")[-1], keep=a.keep, sel=a.sel,
               n_drop=ndrop, n_kept=nkept, step=list(step), layers=f"{len(list(lay))}")
    for j, name in enumerate(("K", "V")):
        e = E[j].clamp_min(1e-30)
        out[name] = dict(
            dropped_energy=float(E[j]),
            kept_rel_err_codec=float(Ekq[j] / Ekept[j].clamp_min(1e-30)),
            rank1_free=1 - float(e_rank1[j] / e),
            ideal_topm={m: float(spec[j, :m].sum() / spec[j].sum()) for m in (1, 2, 4, 8, 16, 32, 64, 128)},
            kept_ideal_topm={m: float(kspec[j, :m].sum() / kspec[j].sum()) for m in (4, 16, 32, 64)},
            spectrum_head=[round(float(x), 5) for x in (spec[j, :16] / spec[j].sum())],
            mean4_gain=1 - float(e_mean4[j] / e),
            sweep={f"m{mm}b{bb}": dict(B=round(mm * bb / 8, 4), red=1 - float(err[(mm, bb)][j] / e))
                   for (mm, bb) in sweep},
        )
    print(json.dumps(out, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
