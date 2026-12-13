"""S2 CPU diagnostic: share one direction between adjacent deep layers, spend the saved bytes on more kept rows.

For each pair of adjacent layers in the deeper half, both layers keep the same positions (by summed window mass).
Per kept row and head, the pair stores one unit direction, the normalized sum of the two layers' unit rows (slerp at
t=.5), and each layer's norm, for K and for V. A merged row costs one row plus four fp16 norms, so at equal bytes
every layer keeps more rows than the unmerged control.
Arms on held lookup lines, P11 metric (attention output and logZ SSE against the full cache):
  A    keep .10 everywhere, no merge (the byte reference)
  E    keep .1333 everywhere, no merge (a third more bytes; ceiling for what the extra rows can buy)
  M    merged deep pairs, keep chosen so the bytes equal A
Run: python s2.py --out s2.jsonl
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "p11"))
import p11  # noqa: E402

NORM_BYTES = 4 * 2  # fp16 norms of K and V in both layers of a pair


def mass(Q, K, P):
    """Window-query attention mass per KV head, sinks and window forced in (as p11.select)."""
    Hq, Hk, d = Q.shape[0], K.shape[0], K.shape[2]
    t = torch.arange(P - p11.WINDOW, P)
    logits = Q[:, t] @ K[:, :P].repeat_interleave(Hq // Hk, 0).transpose(1, 2) / math.sqrt(d)
    logits = logits.masked_fill(torch.arange(P)[None, :] > t[:, None], float("-inf"))
    m = logits.softmax(-1).sum(1).reshape(Hk, Hq // Hk, P).sum(1)
    m[:, :p11.SINK] = float("inf")
    m[:, P - p11.WINDOW:] = float("inf")
    return m


def top(m, keep, P):
    kept = torch.zeros(m.shape, dtype=torch.bool)
    kept.scatter_(1, m.topk(max(round(keep * P), p11.SINK + p11.WINDOW), dim=1).indices, True)
    return kept


def merge(a, b):
    """Both rows rebuilt from the shared direction (normalized sum of unit rows) and their own norms."""
    na, nb = a.norm(dim=-1, keepdim=True), b.norm(dim=-1, keepdim=True)
    u = a / na.clamp_min(1e-12) + b / nb.clamp_min(1e-12)
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return na * u, nb * u


def pairs(L):
    return [(l, l + 1) for l in range(L // 2, L - 1, 2)]


def equal_keep(L, keep, n_pairs):
    """Keep for M so that its bytes equal `keep` everywhere without merging."""
    merged_rows = n_pairs * (1 + NORM_BYTES / p11.ROW_BYTES)
    return keep * L / (L - 2 * n_pairs + merged_rows)


def run(model, tok, seeds, keep=0.10, lookups=30, records=60, pair_list=None):
    out = []
    for s in seeds:
        prefix, cont = p11.document(s, records=records, lookups=lookups)
        pre, lines, P = p11.forward(model, tok, prefix, cont)
        L = len(pre)
        pr = pair_list if pair_list is not None else pairs(L)
        km = equal_keep(L, keep, len(pr))
        caches = {"A": {}, "E": {}, "M": {}}
        cos = []
        for li, (Q, K, V) in pre.items():
            m = mass(Q, K, P)
            caches["A"][li] = (K, V, top(m, keep, P))
            caches["E"][li] = (K, V, top(m, keep * 4 / 3, P))
        partner = {a: b for a, b in pr} | {b: a for a, b in pr}
        for li, (Q, K, V) in pre.items():
            if li not in partner:
                caches["M"][li] = (K, V, top(mass(Q, K, P), km, P))
                continue
            if li in caches["M"]:
                continue
            lj = partner[li]
            Qj, Kj, Vj = pre[lj]
            kept = top(mass(Q, K, P) + mass(Qj, Kj, P), km, P)
            Ka, Kb = merge(K, Kj)
            Va, Vb = merge(V, Vj)
            caches["M"][li] = (Ka, Va, kept)
            caches["M"][lj] = (Kb, Vb, kept)
            uK = torch.nn.functional.cosine_similarity(K, Kj, dim=-1)[kept]
            uV = torch.nn.functional.cosine_similarity(V, Vj, dim=-1)[kept]
            cos.append((li, lj, float(uK.median()), float(uV.median())))
        sse = {a: [0.0, 0.0] for a in caches}
        for li, (Q, K, V) in pre.items():
            Hq, Hk = Q.shape[0], K.shape[0]
            allp = torch.ones(P, dtype=torch.bool)
            for cap in lines:
                Ql, Kl, Vl = cap[li]
                for hq in range(Hq):
                    h = hq // (Hq // Hk)
                    o_ref, z_ref = p11.attend(Ql[hq], K[h], V[h], allp, None, Kl[h], Vl[h])
                    for a, c in caches.items():
                        o, z = p11.attend(Ql[hq], c[li][0][h], c[li][1][h], c[li][2][h],
                                          None, Kl[h], Vl[h])
                        sse[a][0] += float((o - o_ref).pow(2).sum())
                        sse[a][1] += float((z - z_ref).pow(2).sum())
        out.append(dict(seed=s, P=P, lines=len(lines), keep_M=km, pairs=pr, cos=cos, sse=sse))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="104,105")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    model, tok = p11.load()
    t0 = time.time()
    res = run(model, tok, [int(x) for x in a.seeds.split(",")])
    pooled = {}
    for r in res:
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
        base = r["sse"]["A"]
        print(f"seed {r['seed']}: P={r['P']} held lines {r['lines']} keep_M {r['keep_M']:.4f}")
        print("  held: " + "  ".join(f"{k} out {v[0] / base[0]:.3f} logZ {v[1] / base[1]:.3f}" for k, v in r["sse"].items()))
        print("  median cos on kept rows (K, V) per pair: " + " ".join(f"{a}-{b} {ck:.2f}/{cv:.2f}" for a, b, ck, cv in r["cos"]))
        for k, v in r["sse"].items():
            pooled.setdefault(k, [0.0, 0.0])
            pooled[k][0] += v[0]
            pooled[k][1] += v[1]
    base = pooled["A"]
    print("pooled held: " + "  ".join(f"{k} out {v[0] / base[0]:.4f} logZ {v[1] / base[1]:.4f}" for k, v in pooled.items()))
    M = pooled["M"]
    print(f"gate (M out <= 0.9 A and logZ <= A at equal bytes): "
          f"{'pass' if M[0] <= 0.9 * base[0] and M[1] <= base[1] else 'FAIL'}; total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
