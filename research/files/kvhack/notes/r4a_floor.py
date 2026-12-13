"""r4a step 2: at an EQUAL mean keep budget, how much can adaptive keep lift the floor, and at which granularity?

Water-filling: for a target coverage C, unit i needs keep k_i(C) = the least keep whose own KVzap ranking covers C of
its own mass. Bisect C until mean_i k_i(C) = budget. The resulting C is the floor adaptive keep buys at that budget;
the fixed-keep floor is just min_i coverage_i(budget). Same bytes either way, so the difference is the whole axis.

Granularities: per cell (layer,head), per layer, per span-512 pseudo-item, per (layer, span-512).
"""
import json

import torch

SINK, TAIL = 4, 128
GRID = [i / 200 for i in range(1, 201)]  # keep .005 .. 1.0


def cov_at(s, a, f):
    n = s.numel()
    m = max(1, int(round(f * n)))
    top = s.topk(m).indices
    return float(a[top].sum() / a.sum())


def cov_curve(s, a, grid=GRID):
    order = s.argsort(descending=True)
    csum = (a[order].cumsum(0) / a.sum()).double()
    n = s.numel()
    idx = torch.clamp(torch.tensor([int(round(f * n)) - 1 for f in grid]), 0, n - 1)
    return csum[idx].tolist()


def keep_for(cov, C):
    for f, c in zip(GRID, cov):
        if c >= C:
            return f
    return 1.0


def floor_at_budget(units, budget):
    """units: list of coverage curves. Return the max-min-coverage C reachable with mean keep = budget."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        mean_k = sum(keep_for(u, mid) for u in units) / len(units)
        if mean_k <= budget:
            lo = mid
        else:
            hi = mid
    C = lo
    ks = [keep_for(u, C) for u in units]
    return C, sum(ks) / len(ks), max(ks), ks


def main():
    out = {}
    for path, tag in (("kvhack/out/attn_kvzap_16k.pt", "16k"), ("kvhack/out/attn_kvzap_4k.pt", "4k")):
        d = torch.load(path, map_location="cpu", weights_only=False)
        s, a = d["kvzap"], d["mass"]
        L, H, n = s.shape
        bs = s[:, :, SINK:n - TAIL]
        ba = a[:, :, SINK:n - TAIL]
        nb = bs.shape[2]
        res = {"shape": [L, H, n], "body": nb}

        # ---- granularity A: per cell (layer, head)
        cell_cov = {(l, h): cov_curve(bs[l, h], ba[l, h]) for l in range(L) for h in range(H)}
        units = list(cell_cov.values())
        C, mk, mx, ks = floor_at_budget(units, 0.12)
        fixed_floor = min(u[GRID.index(0.12)] for u in units)
        res["per_cell"] = dict(n=len(units), adaptive_floor=C, mean_keep=mk, max_keep=mx,
                               fixed_floor_12=fixed_floor, fixed_12_median=sorted(u[GRID.index(0.12)]
                                                                                      for u in units)[len(units) // 2])

        # ---- granularity B: per layer (pool the 8 heads of a layer)
        layer_cov = {}
        for l in range(L):
            ss = bs[l].reshape(-1)
            aa = ba[l].reshape(-1)
            layer_cov[l] = cov_curve(ss, aa)
        units = list(layer_cov.values())
        C, mk, mx, ks = floor_at_budget(units, 0.12)
        res["per_layer"] = dict(n=len(units), adaptive_floor=C, mean_keep=mk, max_keep=mx,
                                fixed_floor_12=min(u[GRID.index(0.12)] for u in units))

        # ---- granularity C: per span (pseudo-item, all cells pooled) and D: per (layer, span)
        res["per_span"] = {}
        res["per_layer_span"] = {}
        for span in (512, 1024, 2048):
            if nb < span * 2:
                continue
            spans = [(t0, bs[:, :, t0:t0 + span].reshape(-1), ba[:, :, t0:t0 + span].reshape(-1))
                     for t0 in range(0, nb - span + 1, span)]
            units = [cov_curve(ss, aa) for _, ss, aa in spans]
            C, mk, mx, ks = floor_at_budget(units, 0.12)
            res["per_span"][str(span)] = dict(n=len(units), adaptive_floor=C, mean_keep=mk, max_keep=mx,
                                              fixed_floor_12=min(u[GRID.index(0.12)] for u in units),
                                              fixed_20_floor=min(u[GRID.index(0.20)] for u in units))
            units2 = []
            for l in range(L):
                for t0, _, _ in spans:
                    units2.append(cov_curve(bs[l, :, t0:t0 + span].reshape(-1), ba[l, :, t0:t0 + span].reshape(-1)))
            C2, mk2, mx2, _ = floor_at_budget(units2, 0.12)
            res["per_layer_span"][str(span)] = dict(n=len(units2), adaptive_floor=C2, mean_keep=mk2, max_keep=mx2)

        # ---- variance decomposition of per-cell coverage at .12
        c12 = torch.tensor([[cell_cov[(l, h)][GRID.index(0.12)] for h in range(H)] for l in range(L)], dtype=torch.float64)
        tot = c12.var(unbiased=False)
        res["cov12_variance"] = dict(total=float(tot), between_layer=float(c12.mean(1).var(unbiased=False)),
                                     between_head=float(c12.mean(0).var(unbiased=False)),
                                     within=float((c12 - c12.mean(1, keepdim=True) - c12.mean(0, keepdim=True)
                                                   + c12.mean()).pow(2).mean()))
        out[tag] = res
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
