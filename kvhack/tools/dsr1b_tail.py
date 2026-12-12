"""ds-r1b round 2: what the forced 128-row tail costs in bytes at keep .12, and what the freed bytes buy.

CPU only, no model.  For every (layer, kind, head) it rebuilds v10's normalised coordinates with the fitted
per-head KLT, splits the body into the forced tail (the last TAIL tokens) and the rest, quantises each at the
codec's own steps (body step, tail = body step x KVH_TAILSTEP), bins the symbols into the codec's rANS groups
(half-octave of fixed spread / step, plus the dead-column cutoff) and reports the empirical per-group entropy.
That gives bytes per tail row and bytes per body row without running the model.

Usage:
  uv run --frozen python kvhack/tools/dsr1b_tail.py --kv $KV/generic4k.pt --klt $KV/klt_v1.pt --keep 0.12
"""
import argparse
import json
import math

import torch

THETA = 1_000_000.0
SINK = 4
BIN_LO, BIN_HI = -4, 20
NG = 50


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


def groups(var_row, step, base):
    """v10._groups: (coded mask, group id) per column, for one (layer, kind, head)."""
    v = var_row.double().clamp_min(1e-24).sqrt()
    b = (2 * (v / step).log2()).round().long()
    cb = b >= BIN_LO
    gb = (b.clamp(BIN_LO, BIN_HI) + 4 + base).to(torch.long)
    return cb, gb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", required=True)
    ap.add_argument("--klt", required=True)
    ap.add_argument("--keep", type=float, default=0.12)
    ap.add_argument("--tail", type=int, default=128)
    ap.add_argument("--tailstep", type=float, default=0.5)
    ap.add_argument("--steps", default="1.0,1.5")
    ap.add_argument("--sel", default="norm", choices=("norm", "rand"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    kv = torch.load(a.kv, map_location="cpu", weights_only=True)
    cache = kv["layers"]
    basis, var = torch.load(a.klt, map_location="cpu", weights_only=True)["head_all"]
    q, scale = quantise(basis)
    B = orthonormal(q, scale)
    L = len(cache)
    Hs, n, d = cache[0][0].shape[1], cache[0][0].shape[2], cache[0][0].shape[3]
    cos, sin = rope_cos_sin(n, d)
    nbody = n - SINK
    ntail = min(a.tail, nbody)
    steps = [float(x) for x in a.steps.split(",")]
    gen = torch.Generator().manual_seed(0)

    # histogram[part][group, symbol] with symbols clipped to +-40 (the codec's own clamp is +-32767)
    LIM = 40
    hist = {"body": torch.zeros(2, NG, 2 * LIM + 2, dtype=torch.float64),
            "tail": torch.zeros(2, NG, 2 * LIM + 2, dtype=torch.float64)}
    live = {"body": torch.zeros(2, dtype=torch.float64), "tail": torch.zeros(2, dtype=torch.float64)}
    nhead = {"body": 0, "tail": 0}
    nrows = {"body": 0, "tail": 0}
    # selection accounting: of the forced tail rows, how many are in the global top-keep by the proxy?
    forced = 0
    forced_in_top = 0
    freed = {t: 0 for t in (64, 32)}
    freed_in_top = {t: 0 for t in (64, 32)}

    for l in range(L):
        K, V = cache[l][0][0], cache[l][1][0]
        for j, raw_in in enumerate((K, V)):
            raw = raw_in.float().transpose(0, 1)
            if j == 0:
                raw = derope(raw, cos, sin)
            body = raw[SINK:]
            mu = body.mean(0)
            s = (body - mu).pow(2).mean((0, 2)).sqrt().clamp_min(1e-6)
            xn = (body - mu) / s[None, :, None]
            score = xn.pow(2).sum(-1)
            if a.sel == "rand":
                score = torch.rand(nbody, Hs, generator=gen)
            m = max(int(round(a.keep * nbody * Hs)), Hs * ntail)
            # how many of the forced tail rows would have been selected anyway, without the forcing?
            plain = score.reshape(-1)
            top = torch.zeros(plain.numel(), dtype=torch.bool)
            top[plain.argsort(descending=True)[:m]] = True
            top = top.view(nbody, Hs)
            forced += Hs * ntail
            forced_in_top += int(top[nbody - ntail:].sum())
            for t in (64, 32):
                # rows between token nbody-t and nbody-64 lose their forced status; how many rank high anyway?
                if t < ntail:
                    freed[t] += Hs * (ntail - t)
                    freed_in_top[t] += int(top[nbody - ntail:nbody - t].sum())
            tstep = steps[j] * a.tailstep
            for h in range(Hs):
                y = xn[:, h] @ B[l, j, h]
                cb_b, gb = groups(var[l, j, h], steps[j], 25 * j)
                cb_t, gt = groups(var[l, j, h], tstep, 25 * j)
                for part, sl, cb, g in (("body", slice(0, nbody - ntail), cb_b, gb),
                                        ("tail", slice(nbody - ntail, nbody), cb_t, gt)):
                    yy = y[sl]
                    step = steps[j] if part == "body" else tstep
                    qq = (yy / step).round().clamp(-32767, 32767).long()
                    qq = qq[:, cb].clamp(-LIM, LIM) + LIM
                    gg = g[cb]
                    idx = (gg[None, :] * (2 * LIM + 2) + qq).reshape(-1)
                    hist[part][j] += torch.bincount(idx, minlength=NG * (2 * LIM + 2)).view(
                        NG, 2 * LIM + 2).double()
                    live[part][j] += float(cb.sum()) / d
                    nhead[part] += 1
                    nrows[part] += yy.shape[0]

    out = dict(kv=a.kv.split("/")[-1], klt=a.klt.split("/")[-1], keep=a.keep, tail=a.tail,
               tailstep=a.tailstep, steps=steps, sel=a.sel, nbody=nbody, ntail=ntail,
               nrows=nrows, forced=forced, forced_in_top_keep=forced_in_top,
               freed=freed, freed_in_top=freed_in_top)
    per = {}
    for j, name in enumerate(("K", "V")):
        row = {}
        for part in ("body", "tail"):
            H = hist[part][j]
            tot = H.sum()
            if tot == 0:
                continue
            p = H / tot
            ent = -(p[p > 0] * p[p > 0].log2()).sum()
            livecols = float(live[part][j]) / max(nhead[part], 1)
            row[part] = dict(bits_per_value=float(ent), live_columns=livecols,
                             bytes_per_row=float(ent * livecols * d / 8),
                             symbols=float(tot))
        if "body" in row and "tail" in row:
            row["tail_over_body_bytes"] = row["tail"]["bytes_per_row"] / row["body"]["bytes_per_row"]
        per[name] = row
    out["per_kind"] = per
    # archive composition at this keep, per (layer, kind): kept rows split into forced tail and free body
    kept_per_lk = int(round(a.keep * nbody * Hs))
    tail_per_lk = Hs * ntail
    tot_bytes = 0.0
    tot_tail = 0.0
    for j in ("K", "V"):
        bt = per[j]["body"]["bytes_per_row"]
        tt = per[j]["tail"]["bytes_per_row"]
        tot_tail += tail_per_lk * tt
        tot_bytes += tail_per_lk * tt + (kept_per_lk - tail_per_lk) * bt
    tot_bytes *= L
    tot_tail *= L
    out["archive"] = dict(kept_rows_per_layer_kind=kept_per_lk, forced_tail_per_layer_kind=tail_per_lk,
                          free_body_per_layer_kind=kept_per_lk - tail_per_lk,
                          bytes_total=round(tot_bytes, 0), bytes_tail=round(tot_tail, 0),
                          tail_share=round(tot_tail / tot_bytes, 4),
                          tail_row_share=round(tail_per_lk / kept_per_lk, 4))
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
