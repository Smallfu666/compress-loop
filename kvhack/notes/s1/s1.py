"""S1 CPU diagnostic: fill evicted rows with K/V synthesised from the token sequence alone.

The archive would carry the token ids (about 17 bits a token) and the kept rows. For every evicted position the
decoder writes K/V predicted by a model-free surrogate stored in the assets: a per-layer ridge map from the reduced
input embeddings of the token and its 3 predecessors to the pre-RoPE K and the V of all KV heads, with RoPE applied
at the original position. The decoder needs no model.
Arms on held lookup lines (P11 replay setup, keep .10 by window mass):
  A drop evicted rows, B P11 mean summary, F64 and F128 fill from 64-d and 128-d reduced embeddings,
  F1024 fill from the full embeddings (upper bound, too large for 8B assets).
The surrogate is fitted on other documents only. Run: python kvhack/notes/s1/s1.py --out s1.jsonl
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

WINDOW_TOKENS = 4


def rotate_half(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


def rope_tables(model, n):
    pos = torch.arange(n)[None]
    cos, sin = model.model.rotary_emb(torch.zeros(1, dtype=torch.float32), pos)
    return cos[0].float(), sin[0].float()  # [n, d]


def derope(k, cos, sin):
    return k * cos - rotate_half(k) * sin


def rerope(k, cos, sin):
    return k * cos + rotate_half(k) * sin


def features(table, ids):
    """[n, WINDOW_TOKENS * r + 1]: reduced embeddings of the token and its predecessors (zeros before the start)."""
    e = table[ids]
    n, r = e.shape
    cols = [torch.cat([torch.zeros(j, r), e[:n - j]]) for j in range(WINDOW_TOKENS)]
    return torch.cat(cols + [torch.ones(n, 1)], 1)


def reduced_table(model, r):
    E = model.model.embed_tokens.weight.detach().float()
    if r >= E.shape[1]:
        return E
    mu = E.mean(0)
    C = (E - mu).T @ (E - mu) / E.shape[0]
    vecs = torch.linalg.eigh(C).eigenvectors[:, -r:]
    return (E - mu) @ vecs


def targets(pre, cos, sin):
    """Per layer [n, 2 * Hk * d]: pre-RoPE K then V of every KV head."""
    out = {}
    for li, (Q, K, V) in pre.items():
        kp = derope(K, cos[:K.shape[1]], sin[:K.shape[1]])
        out[li] = torch.cat([kp.transpose(0, 1).reshape(K.shape[1], -1), V.transpose(0, 1).reshape(V.shape[1], -1)], 1)
    return out


def fit(Xs, Ys, lam=1e-3):
    X = torch.cat(Xs).double()
    G = X.T @ X
    G += lam * G.trace() / G.shape[0] * torch.eye(G.shape[0], dtype=G.dtype)
    W = {li: torch.linalg.solve(G, X.T @ torch.cat([Y[li] for Y in Ys]).double()).float() for li in Ys[0]}
    return W


def run(model, tok, train_seeds, test_seeds, ranks=(64, 128, 1024), keep=0.10, lookups=30, records=60):
    t0 = time.time()
    tables = {r: reduced_table(model, r) for r in ranks}
    train = []
    for s in train_seeds:
        prefix, _ = p11.document(s, records=records, lookups=1)
        pre, _, P = p11.forward(model, tok, prefix, [])
        ids = torch.tensor(tok(prefix, add_special_tokens=False).input_ids)
        cos, sin = rope_tables(model, P)
        train.append((ids, targets(pre, cos, sin)))
    W = {r: fit([features(tables[r], ids) for ids, _ in train], [Y for _, Y in train]) for r in ranks}
    fit_seconds = time.time() - t0
    results = []
    for s in test_seeds:
        prefix, cont = p11.document(s, records=records, lookups=lookups)
        pre, lines, P = p11.forward(model, tok, prefix, cont)
        ids = torch.tensor(tok(prefix, add_special_tokens=False).input_ids)
        cos, sin = rope_tables(model, P)
        Y = targets(pre, cos, sin)
        arms = ["full", "A", "B"] + [f"F{r}" for r in ranks]
        sse = {a: [0.0, 0.0] for a in arms}
        r2 = {r: [] for r in ranks}
        for li in sorted(pre):
            Q, K, V = pre[li]
            Hq, Hk, d = Q.shape[0], K.shape[0], Q.shape[2]
            grp = Hq // Hk
            kept = p11.select(Q, K, P, keep)
            win = torch.arange(P - p11.WINDOW, P)
            sw = p11.summaries(Q[:, win], K, V, kept, d, win)
            fills = {}
            for r in ranks:
                pred = features(tables[r], ids) @ W[r][li]
                res = (Y[li] - pred).pow(2).sum(0)
                tot = (Y[li] - Y[li].mean(0)).pow(2).sum(0)
                half = Hk * d
                r2[r].append((1 - float(res[:half].sum() / tot[:half].sum()), 1 - float(res[half:].sum() / tot[half:].sum())))
                kh = pred[:, :half].reshape(P, Hk, d).transpose(0, 1)
                vh = pred[:, half:].reshape(P, Hk, d).transpose(0, 1)
                kh = rerope(kh, cos, sin)
                fills[r] = (torch.where(kept[..., None], K, kh), torch.where(kept[..., None], V, vh))
            allp = torch.ones(Hk, P, dtype=torch.bool)
            for cap in lines:
                Ql, Kl, Vl = cap[li]
                for hq in range(Hq):
                    h = hq // grp
                    q = Ql[hq]
                    o_ref, z_ref = p11.attend(q, K[h], V[h], allp[h], None, Kl[h], Vl[h])
                    runs = {"full": (K[h], V[h], allp[h], None), "A": (K[h], V[h], kept[h], None),
                            "B": (K[h], V[h], kept[h], (*sw[h]["mean"], sw[h]["count"]))}
                    for r in ranks:
                        runs[f"F{r}"] = (fills[r][0][h], fills[r][1][h], allp[h], None)
                    for a, (Kp, Vp, m, summ) in runs.items():
                        o, z = p11.attend(q, Kp, Vp, m, summ, Kl[h], Vl[h])
                        sse[a][0] += float((o - o_ref).pow(2).sum())
                        sse[a][1] += float((z - z_ref).pow(2).sum())
        results.append(dict(seed=s, P=P, lines=len(lines), sse=sse,
                            r2={str(r): v for r, v in r2.items()}))
    return results, fit_seconds


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="101,102,103")
    ap.add_argument("--test", default="104,105")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    model, tok = p11.load()
    t0 = time.time()
    res, fit_s = run(model, tok, [int(x) for x in a.train.split(",")], [int(x) for x in a.test.split(",")])
    pooled = {}
    for r in res:
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
        base = r["sse"]["A"]
        print(f"seed {r['seed']}: P={r['P']} held lines {r['lines']}")
        print("  held: " + "  ".join(f"{k} out {v[0] / base[0]:.3f} logZ {v[1] / base[1]:.3f}" for k, v in r["sse"].items()))
        for rank, v in r["r2"].items():
            k2, v2 = zip(*v)
            print(f"  R2 F{rank}: K layers 0/1/2/mid/last {k2[0]:.3f}/{k2[1]:.3f}/{k2[2]:.3f}/{k2[len(k2) // 2]:.3f}/{k2[-1]:.3f}"
                  f"  V {v2[0]:.3f}/{v2[1]:.3f}/{v2[2]:.3f}/{v2[len(v2) // 2]:.3f}/{v2[-1]:.3f}"
                  f"  median K {sorted(k2)[len(k2) // 2]:.3f} V {sorted(v2)[len(v2) // 2]:.3f}")
        for k, v in r["sse"].items():
            pooled.setdefault(k, [0.0, 0.0])
            pooled[k][0] += v[0]
            pooled[k][1] += v[1]
    base = pooled["A"]
    print("pooled held: " + "  ".join(f"{k} out {v[0] / base[0]:.4f} logZ {v[1] / base[1]:.4f}" for k, v in pooled.items()))
    ok = {k: pooled[k][0] <= 0.8 * base[0] and pooled[k][1] <= base[1] for k in ("F64", "F128")}
    verdict = "pass" if ok["F64"] else "unclear (only the rank too large for 8B assets passes)" if ok["F128"] else "FAIL"
    print(f"gate (out <= 0.8 A and logZ <= A): F64 {ok['F64']}, F128 {ok['F128']} -> {verdict}; "
          f"fit {fit_s:.0f} s, total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
