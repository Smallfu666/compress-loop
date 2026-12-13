"""r3a CPU guard: the packed attention-selection candidate is the codec we think it is, before it costs a GPU job.

Three checks, all on CPU, no model:
  1. _mass() equals a brute-force causal softmax mass on a small case (the shipped method, not a copy).
  2. observe_prefill -> compress -> decompress round-trips on a fake 36-layer cache: shapes, finite values,
     keep fraction near the configured one, forced sink/tail rows present.
  3. the attention arm and the KVzap arm keep *different* rows on the same cache (the comparison is not vacuous).

Usage: python notes/r3a_cpu_check.py [--n 400]
"""
import argparse
import importlib.util
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load(path):
    spec = importlib.util.spec_from_file_location("cand_" + os.path.basename(os.path.dirname(path)), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def brute_mass(q, k, nq=None):
    """Reference: mean over causal queries of the softmax weight each token receives, summed over the query heads
    that share a kv head. q [1,hq,n,d], k [1,hk,n,d]."""
    hk, hq, n, d = k.shape[1], q.shape[1], k.shape[2], k.shape[3]
    g = hq // hk
    out = torch.zeros(hk, n, dtype=torch.float64)
    idx = torch.arange(n) if nq is None else torch.arange(0, n, max(1, -(-n // nq)))
    for t in idx.tolist():
        for h in range(hk):
            tot = torch.zeros(n, dtype=torch.float64)
            for j in range(g):
                logit = (q[0, h * g + j, t].double() @ k[0, h].double().T) * d ** -0.5
                logit[t + 1:] = float("-inf")
                tot += torch.softmax(logit, -1)
            out[h] += tot
    return out / idx.numel()


def fake_cache(L, H, n, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    kv = []
    for _ in range(L):
        k = torch.randn(1, H, n, d, generator=g)
        v = torch.randn(1, H, n, d, generator=g)
        kv.append((k, v))
    return kv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--attn", default=os.path.join(ROOT, "out/attn12/compress.py"))
    ap.add_argument("--kvzap", default=os.path.join(ROOT, "out/kvzap12/compress.py"))
    a = ap.parse_args()

    A = load(a.attn)
    comp = A.KVCompressor(None, None)
    print(f"attn arm: keep={comp.keep} sel={comp.sel} nq={comp.nq} step={comp.step} norm={comp.norm} "
          f"unit={comp.unit} assets_layers={comp.w.shape[0]}")
    K = load(a.kvzap)
    kc = K.KVCompressor(None, None)
    print(f"kvzap arm: keep={kc.keep} sel={kc.sel} selnorm={kc.selnorm} step={kc.step} norm={kc.norm}")

    # 1. _mass against brute force on a small case, nq small enough to enumerate.
    n_small, hk, g, d = 48, 8, 4, 128
    qs = torch.randn(1, hk * g, n_small, d)
    ks = torch.randn(1, hk, n_small, d)
    comp.nq = 8  # 48 tokens, stride 6 -> 8 queries
    got = comp._mass(qs, ks)
    want = brute_mass(qs, ks, nq=8)
    err = (got.double() - want).abs().max().item()
    scale = want.abs().max().item()
    print(f"1. _mass vs brute force: max_abs_err={err:.3e} (max value {scale:.3e}) -> "
          f"{'OK' if err < 1e-6 * max(scale, 1) else 'FAIL'}")
    assert err < 1e-6 * max(scale, 1), err

    # 2. round trip on a fake 36-layer cache.
    L, H, n, d = 36, 8, a.n, 128
    kv = fake_cache(L, H, n, d)
    torch.manual_seed(0)
    q = torch.randn(1, 32, n, d)
    for li in range(L):
        comp.observe_prefill(li, torch.zeros(1, n, 4096), q, kv[li][0], kv[li][1])
    print(f"2. observed {len(comp.seen)} layers, score shape {tuple(comp.seen[0].shape)}")
    mass_all = torch.stack([comp.seen[li] for li in range(L)]).clone()  # compress() clears self.seen
    obj = comp.compress(kv, [q[:, :, -1:] for _ in range(L)], {"input_ids": torch.zeros(1, n), "context_length": n})
    dec = A.KVCompressor(None, None)
    out = dec.decompress(obj)
    # The decoder packs each head's kept rows to the front of the token axis, so the mask is a prefix of length
    # nsink + kept body rows: the sinks are rows 0..3 and the forced tail is the last TAIL rows of that prefix.
    nbody = n - A.SINK
    # One global budget over the body: heads keep different counts, and the forced tail only binds while it is
    # larger than the budget itself.
    body_kept = max(int(round(comp.keep * L * H * nbody)), L * H * min(A.TAIL, nbody))
    expect = (L * H * A.SINK + body_kept) / (L * H * n)
    kept = 0
    for li, e in enumerate(out):
        k, v = e[0], e[1]
        assert k.shape == v.shape and k.shape[0] == 1 and k.shape[1] == H and k.shape[2] == n and k.shape[3] == d, k.shape
        assert torch.isfinite(k).all() and torch.isfinite(v).all(), f"layer {li} non-finite"
        assert len(e) == 3 and e[2] is not None, f"layer {li}: no keep mask"
        m = e[2]
        assert m.dtype == torch.bool and m.shape == (1, H, n), (m.dtype, m.shape)
        cnt = m.sum(-1)
        for h in range(H):
            c = int(cnt[0, h])
            assert m[0, h, :c].all() and not m[0, h, c:].any(), f"layer {li} head {h}: mask is not a prefix"
            assert c >= A.SINK + min(A.TAIL, nbody), f"layer {li} head {h}: sinks or the tail were dropped ({c})"
        kept += int(cnt.sum())
    frac = kept / (H * n * len(out))
    print(f"   rows kept {frac:.4f}, expected {expect:.4f} (configured {comp.keep}, forced tail {A.TAIL}); "
          f"every layer returned, mask a prefix, sinks and tail present -> "
          f"{'OK' if abs(frac - expect) < 0.01 else 'FAIL'}")
    assert abs(frac - expect) < 0.01, (frac, expect)

    # 3. the two arms must not keep the same rows: compare the body selection masks in the two archives, and how
    #    much of the same cache's attention mass each one retains.
    for li in range(L):
        kc.observe_prefill(li, torch.randn(1, n, 4096), q, kv[li][0], kv[li][1])  # same cache, different scores
    obj2 = kc.compress(kv, [q[:, :, -1:] for _ in range(L)], {"input_ids": torch.zeros(1, n), "context_length": n})

    def body_mask(o):
        return A.unpack_mask(o["mask"], L * H, n - A.SINK).view(L, H, n - A.SINK)

    m1, m2 = body_mask(obj), body_mask(obj2)
    assert int(m1.sum()) == int(m2.sum()), (int(m1.sum()), int(m2.sum()))
    jac = int((m1 & m2).sum()) / int((m1 | m2).sum())
    mass = mass_all[:, :, A.SINK:]  # the attn arm's own score on the same cache
    tot = mass.double().sum()
    r1, r2 = mass[m1].double().sum() / tot, mass[m2].double().sum() / tot
    print(f"3. attention-arm vs kvzap-arm body-row Jaccard {jac:.3f} -> "
          f"{'OK (different sets)' if jac < 0.9 else 'FAIL (same sets)'}")
    print(f"   mass retained on the same cache: attn {r1:.3f} vs kvzap {r2:.3f} (random rows would give "
          f"{float(m1.sum()) / m1.numel():.3f})")
    assert jac < 0.9, jac
    print("ALL OK")


if __name__ == "__main__":
    main()
