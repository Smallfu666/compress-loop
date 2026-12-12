"""S1c attribution: S1's embedding-table fill (not submittable, counterfactual only) fitted on the same docstring
calibration as S1c and scored on the same held documents. Separates the effect of leaving S1's training
distribution from the effect of replacing token ids by counted layer-0 latents.
Run: python attrib.py
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s1c  # noqa: E402
from s1c import p11, s1  # noqa: E402


def main():
    torch.set_num_threads(2)
    model, tok = p11.load()
    t0 = time.time()
    table = s1.reduced_table(model, 64)
    ids_of = lambda text: torch.tensor(tok(text, add_special_tokens=False).input_ids)  # noqa: E731
    Xs, Ys = [], []
    for prefix, _ in s1c.text_docs(s1c.CALIB_MODS, 3, lines=0):
        pre, _, P = p11.forward(model, tok, prefix, [])
        cos, sin = s1.rope_tables(model, P)
        Ys.append(s1.targets(pre, cos, sin))
        Xs.append(s1.features(table, ids_of(prefix)))
        del pre
    W = s1.fit(Xs, Ys)
    tests = [("records", *p11.document(s, lookups=30)) for s in (104, 105)]
    tests += [("docstrings", p, c) for p, c in s1c.text_docs(s1c.TEST_MODS, 2)]
    pooled = {}
    for kind, prefix, cont in tests:
        pre, lines, P = p11.forward(model, tok, prefix, cont)
        cos, sin = s1.rope_tables(model, P)
        X = s1.features(table, ids_of(prefix))
        sse = {"A": [0.0, 0.0], "F64doc": [0.0, 0.0]}
        for li, (Q, K, V) in pre.items():
            Hq, Hk, d = Q.shape[0], K.shape[0], Q.shape[2]
            kept = p11.select(Q, K, P, 0.10)
            F = X @ W[li]
            kh = s1.rerope(F[:, :Hk * d].reshape(P, Hk, d).transpose(0, 1), cos, sin)
            vh = F[:, Hk * d:].reshape(P, Hk, d).transpose(0, 1)
            Kf, Vf = torch.where(kept[..., None], K, kh), torch.where(kept[..., None], V, vh)
            allp = torch.ones(P, dtype=torch.bool)
            for cap in lines:
                Ql, Kl, Vl = cap[li]
                for hq in range(Hq):
                    h = hq // (Hq // Hk)
                    o_ref, z_ref = p11.attend(Ql[hq], K[h], V[h], allp, None, Kl[h], Vl[h])
                    for a, (Kp, Vp, m) in {"A": (K[h], V[h], kept[h]), "F64doc": (Kf[h], Vf[h], allp)}.items():
                        o, z = p11.attend(Ql[hq], Kp, Vp, m, None, Kl[h], Vl[h])
                        sse[a][0] += float((o - o_ref).pow(2).sum())
                        sse[a][1] += float((z - z_ref).pow(2).sum())
        b = sse["A"]
        print(f"{kind}: P={P} F64doc out {sse['F64doc'][0] / b[0]:.3f} logZ {sse['F64doc'][1] / b[1]:.3f}")
        for k, v in sse.items():
            acc = pooled.setdefault(kind, {}).setdefault(k, [0.0, 0.0])
            acc[0] += v[0]
            acc[1] += v[1]
    for kind, acc in pooled.items():
        print(f"{kind} pooled: F64doc out {acc['F64doc'][0] / acc['A'][0]:.4f} logZ {acc['F64doc'][1] / acc['A'][1]:.4f}")
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
