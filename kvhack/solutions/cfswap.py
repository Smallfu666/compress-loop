"""GM .078 with counterfactual output-error swaps (Codex round 10, backup; a bounded take on #135).

1. v10 (KVH_SCORE=kvzip+gm) computes the GM scores once and selects its mask as usual.
2. Per layer and KV head, with CFS_Q repeat-prefill replay queries per KV head (evenly spaced positions, pooled
   over the GQA group), using the original bf16 K / V:
     Y = full-cache attention output, o = output over the retained set (sinks + kept body + tail), E = o - Y.
     addition of rejected row j:  o+ = o + a (v_j - o),  a = e_j / (Z + e_j)
     deletion of retained row i:  o- = o - b (v_i - o),  b = e_i / (Z - e_i)
     change in squared error = sum_q 2c E.(v - o) + c^2 |v - o|^2, from batched matmuls (no q x cand x d tensor).
   Removal candidates: the bottom CFS_REM (20 %) of retained non-tail body rows by GM score.
   Addition candidates: the top rejected non-tail body rows by GM score, as many as the head's retained body rows.
   Additions sorted by benefit, removals by increasing damage, paired in order; a pair is accepted while
   benefit > damage, at most CFS_CAP (10 %) of the head's body rows. All accepted swaps applied at once.
3. The swapped mask goes through the unchanged v10 codec; per-head row counts are identical. Decompress is v10.
"""
import json, math, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v10  # noqa: E402

QPH = int(os.environ.get("CFS_Q", "512"))  # replay queries per KV head, pooled over the GQA group
REM = float(os.environ.get("CFS_REM", "0.2"))
CAP = float(os.environ.get("CFS_CAP", "0.1"))
LOG = os.environ.get("CFS_LOG", "")


def _sse_change(E, o, Eo, oo, Vc, coef):
    """Sum over queries of |E + coef (v - o)|^2 - |E|^2 for each candidate column. E, o [N, d]; Vc [C, d]; coef [N, C]."""
    Eu = E @ Vc.T - Eo[:, None]
    uu = (Vc * Vc).sum(1)[None] - 2 * (o @ Vc.T) + oo[:, None]
    return (2 * coef * Eu + coef * coef * uu).sum(0)


def head_swaps(q, K, V, keep, rem, add, cap):
    """q [N, d], K / V [n, d] float; keep [n] bool retained set; rem: retained candidate positions; add: rejected
    candidate positions; cap: max swaps. Returns (removed positions, added positions, benefits, damages)."""
    d = q.shape[1]
    s = q @ K.T / math.sqrt(d)
    e = torch.exp(s - s.amax(1, keepdim=True))
    Y = (e @ V) / e.sum(1, keepdim=True)
    eR = e[:, keep]
    Z = eR.sum(1)
    o = (eR @ V[keep]) / Z[:, None]
    E = o - Y
    Eo, oo = (E * o).sum(1), (o * o).sum(1)
    ea = e[:, add]
    benefit = -_sse_change(E, o, Eo, oo, V[add], ea / (Z[:, None] + ea))
    er = e[:, rem]
    damage = _sse_change(E, o, Eo, oo, V[rem], -er / (Z[:, None] - er).clamp_min(1e-30))
    bs, bi = benefit.sort(descending=True)
    ds, di = damage.sort()
    m = min(cap, bs.numel(), ds.numel())
    ok = (bs[:m] > ds[:m]).long()
    k = int(ok.cumprod(0).sum()) if m else 0  # benefits fall and damages rise, so stop at the first failure
    return rem[di[:k]], add[bi[:k]], bs[:k], ds[:k]


class KVCompressor:
    def __init__(self, model, tokenizer):
        self.base = v10.KVCompressor(model, tokenizer)
        self.model, self.tok = model, tokenizer
        self.query_window = getattr(self.base, "query_window", 64)

    def observe_prefill(self, *a):
        return self.base.observe_prefill(*a)

    @torch.no_grad()
    def _ref_queries(self, kv, info, per_layer):
        import am
        am.AM_Q = per_layer
        return am.KVCompressor._ref_queries(self, kv, info)

    @torch.no_grad()
    def compress(self, kv, queries, info):
        b = self.base
        if b.score != "kvzip+gm" or b.unit != "head":
            raise ValueError("cfswap needs KVH_SCORE=kvzip+gm and head units")
        H = kv[0][0].shape[1]
        qh = self.model.model.layers[0].self_attn.q_proj.out_features // kv[0][0].shape[3]
        g = qh // H
        Q = self._ref_queries(kv, info, max(1, QPH // g))
        stats = dict(n=kv[0][0].shape[2], body=0, swaps=0, heads_any=0, gain=0.0, nq=int(Q[0].shape[1] * g))
        orig = b._select

        def select(S, nsink, nbody, ntail):
            mask = orig(S, nsink, nbody, ntail)
            if mask.dim() != 3 or nbody <= ntail:
                return mask
            mask = mask.clone()
            nb = nbody - ntail  # swappable body positions (tail excluded)
            for l, (k, v) in enumerate(kv):
                for h in range(H):
                    sc = S[l, h, nsink:nsink + nb]
                    mk = mask[l, h, :nb]
                    kept = mk.nonzero().squeeze(1)
                    cnt = kept.numel()
                    ncap = int(CAP * cnt)
                    if ncap == 0:
                        stats["body"] += cnt
                        continue
                    nrem = max(1, int(round(REM * cnt)))
                    rem = kept[sc[kept].argsort()[:nrem]]
                    rej = (~mk).nonzero().squeeze(1)
                    add = rej[sc[rej].argsort(descending=True)[:cnt]]
                    keep = torch.ones(kv[l][0].shape[2], dtype=torch.bool, device=mask.device)
                    keep[nsink:nsink + nb] = mk
                    q = Q[l][h * g:(h + 1) * g].reshape(-1, Q[l].shape[-1]).float()
                    r, a, bs, ds = head_swaps(q, k[0, h].float(), v[0, h].float(), keep, rem + nsink, add + nsink, ncap)
                    if r.numel():
                        mask[l, h, r - nsink] = False
                        mask[l, h, a - nsink] = True
                        stats["heads_any"] += 1
                        stats["gain"] += float((bs - ds).sum())
                    stats["body"] += cnt
                    stats["swaps"] += r.numel()
            return mask

        b._select = select
        try:
            c = b.compress(kv, queries, info)
        finally:
            del b._select
        if LOG:
            stats["frac"] = stats["swaps"] / max(stats["body"], 1)
            with open(LOG, "a") as fh:
                fh.write(json.dumps(stats) + "\n")
        return c

    def decompress(self, c):
        return self.base.decompress(c)
