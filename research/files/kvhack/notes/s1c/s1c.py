"""S1c CPU check: S1's refill of evicted rows, with no embedding, weights or token ids in the decoder.

Encoder: per token, the document's own layer-0 pre-RoPE K and V (all KV heads) projected on a fixed r-dim basis,
quantized to b bits per dimension with one fp16 scale per dimension and document. These bits are part of the archive.
Decoder: the same fixed basis and a per-layer ridge map from the quantized latents of the token and its 3 predecessors
to pre-RoPE K and V, RoPE re-applied at the original position; it fills every evicted row.
Basis and maps are fitted on public calibration text only (Python standard-library docstrings, modules CALIB_MODS).
Held documents are of other kinds: P11 synthetic record documents 104/105 and docstrings of other modules.
Run: python s1c.py --out s1c.jsonl
"""
import argparse
import importlib
import inspect
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "p11"))
sys.path.insert(0, os.path.join(HERE, "..", "s1"))
import p11  # noqa: E402
import s1  # noqa: E402

CALIB_MODS = ["argparse", "collections", "logging", "unittest", "email.message", "http.client", "json", "difflib",
              "textwrap", "calendar", "csv", "pathlib", "subprocess", "threading", "configparser", "string"]
TEST_MODS = ["decimal", "fractions", "statistics", "heapq", "itertools", "functools", "shutil", "tarfile", "zipfile",
             "socket", "sqlite3", "datetime", "random", "inspect", "pickle", "enum"]
CHUNK_CHARS = 9000
ARMS = {"Z64": (64, None), "Z64q4": (64, 4), "Z32q4": (32, 4)}


def stdlib_text(mods):
    parts = []
    for m in mods:
        mod = importlib.import_module(m)
        parts.append(inspect.getdoc(mod) or "")
        for name, obj in sorted(vars(mod).items()):
            if name.startswith("_") or getattr(obj, "__module__", None) != mod.__name__:
                continue
            doc = inspect.getdoc(obj)
            if doc:
                parts.append(f"{name}: {doc}")
    return "\n\n".join(p for p in parts if p)


def text_docs(mods, count, lines=30):
    """(prefix, continuation lines) pairs cut from consecutive slices of the docstring text."""
    text = stdlib_text(mods)
    docs, pos = [], 0
    for _ in range(count):
        prefix = text[pos:pos + CHUNK_CHARS]
        rest = [x for x in text[pos + CHUNK_CHARS:pos + CHUNK_CHARS + 6000].split("\n") if 20 <= len(x.strip()) <= 200]
        docs.append((prefix, [" " + x.strip() for x in rest[:lines]]))
        pos += CHUNK_CHARS + 6000
    return docs


def window(z):
    n, r = z.shape
    return torch.cat([torch.cat([torch.zeros(j, r), z[:n - j]]) for j in range(s1.WINDOW_TOKENS)] + [torch.ones(n, 1)], 1)


def quantize(z, bits):
    """Per-dimension step 3 sd / (2^(b-1) - 1), clipped; returns dequantized latents and metadata bytes."""
    if bits is None:
        return z, 0
    top = 2 ** (bits - 1) - 1
    step = (3 * z.std(0) / top).clamp_min(1e-8).half().float()
    return (z / step).round().clamp(-top - 1, top) * step, 2 * z.shape[1]


def latents(Y0, basis, r, bits):
    mu, U = basis
    return quantize((Y0 - mu) @ U[:, -r:], bits)


def calibrate(model, tok, docs, lam=1e-3):
    targets = []
    for prefix, _ in docs:
        pre, _, P = p11.forward(model, tok, prefix, [])
        cos, sin = s1.rope_tables(model, P)
        targets.append(s1.targets(pre, cos, sin))
        del pre
    Y0 = torch.cat([t[0] for t in targets]).double()
    mu = Y0.mean(0)
    U = torch.linalg.eigh((Y0 - mu).T @ (Y0 - mu)).eigenvectors
    basis = (mu.float(), U.float())
    maps = {}
    for arm, (r, bits) in ARMS.items():
        Xs = [window(latents(t[0], basis, r, bits)[0]) for t in targets]
        maps[arm] = s1.fit(Xs, targets, lam)
    return basis, maps, sum(t[0].shape[0] for t in targets)


def evaluate(model, tok, kind, prefix, cont, basis, maps, keep=0.10):
    pre, lines, P = p11.forward(model, tok, prefix, cont)
    cos, sin = s1.rope_tables(model, P)
    Y = s1.targets(pre, cos, sin)
    fills, meta = {}, {}
    for arm, (r, bits) in ARMS.items():
        z, meta[arm] = latents(Y[0], basis, r, bits)
        X = window(z)
        fills[arm] = {li: X @ W for li, W in maps[arm].items()}
    sse = {a: [0.0, 0.0] for a in ["A", *ARMS]}
    for li, (Q, K, V) in pre.items():
        Hq, Hk, d = Q.shape[0], K.shape[0], Q.shape[2]
        kept = p11.select(Q, K, P, keep)
        filled = {}
        for arm, F in fills.items():
            kh = s1.rerope(F[li][:, :Hk * d].reshape(P, Hk, d).transpose(0, 1), cos, sin)
            vh = F[li][:, Hk * d:].reshape(P, Hk, d).transpose(0, 1)
            filled[arm] = (torch.where(kept[..., None], K, kh), torch.where(kept[..., None], V, vh))
        allp = torch.ones(P, dtype=torch.bool)
        for cap in lines:
            Ql, Kl, Vl = cap[li]
            for hq in range(Hq):
                h = hq // (Hq // Hk)
                o_ref, z_ref = p11.attend(Ql[hq], K[h], V[h], allp, None, Kl[h], Vl[h])
                runs = {"A": (K[h], V[h], kept[h])} | {a: (f[0][h], f[1][h], allp) for a, f in filled.items()}
                for a, (Kp, Vp, m) in runs.items():
                    o, z = p11.attend(Ql[hq], Kp, Vp, m, None, Kl[h], Vl[h])
                    sse[a][0] += float((o - o_ref).pow(2).sum())
                    sse[a][1] += float((z - z_ref).pow(2).sum())
    latent_bytes = {a: (r * bits / 8 if bits else None) for a, (r, bits) in ARMS.items()}
    return dict(kind=kind, P=P, lines=len(lines), sse=sse, meta_bytes=meta, latent_bytes_per_token=latent_bytes)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    model, tok = p11.load()
    t0 = time.time()
    basis, maps, ncal = calibrate(model, tok, text_docs(CALIB_MODS, 3, lines=0))
    print(f"calibration: {ncal} tokens of docstrings, {time.time() - t0:.0f} s")
    tests = [("records", *p11.document(s, lookups=30)) for s in (104, 105)]
    tests += [("docstrings", p, c) for p, c in text_docs(TEST_MODS, 2)]
    pooled, by_kind = {}, {}
    for kind, prefix, cont in tests:
        r = evaluate(model, tok, kind, prefix, cont, basis, maps)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
        base = r["sse"]["A"]
        print(f"{kind}: P={r['P']} held lines {r['lines']}  " + "  ".join(
            f"{k} out {v[0] / base[0]:.3f} logZ {v[1] / base[1]:.3f}" for k, v in r["sse"].items()))
        for k, v in r["sse"].items():
            for acc in (pooled, by_kind.setdefault(kind, {})):
                acc.setdefault(k, [0.0, 0.0])
                acc[k][0] += v[0]
                acc[k][1] += v[1]
    for kind, acc in [*by_kind.items(), ("pooled", pooled)]:
        b = acc["A"]
        print(f"{kind}: " + "  ".join(f"{k} out {v[0] / b[0]:.4f} logZ {v[1] / b[1]:.4f}" for k, v in acc.items()))
    ok = pooled["Z64q4"][0] <= 0.8 * pooled["A"][0] and pooled["Z64q4"][1] <= pooled["A"][1] and all(
        acc["Z64q4"][0] < acc["A"][0] for acc in by_kind.values())
    print(f"gate (Z64q4 pooled out <= 0.8 A, logZ <= A, each kind out < A): {'pass' if ok else 'FAIL'}; "
          f"latent 32 B/token + 128 B per document at 8B; total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
