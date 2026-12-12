"""r4b CPU guard: the packed hybrid candidate keeps KVzap's per-cell counts, before it costs a GPU job.

  1. observe_prefill -> compress -> decompress round-trips on a fake 36-layer cache: every layer returned, finite,
     mask a prefix, sinks and forced tail present, kept fraction near the configured one.
  2. BUDGET INVARIANT (the whole point of the arm): the hybrid mask has exactly the per-(layer, head) row counts
     that the KVzap-only `_select_base` produces from the same scores, so the cross-head budget is untouched and
     only the within-cell order changed.
  3. the row sets are not the same, so the comparison against the KVzap control is not vacuous.

Usage: python kvhack/notes/r4b_cpu_check.py [--n 400]
"""
import argparse
import importlib.util
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load(path):
    spec = importlib.util.spec_from_file_location("cand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--cand", default=os.path.join(ROOT, "out/r4b_hybrid12/compress.py"))
    a = ap.parse_args()

    A = load(a.cand)
    comp = A.KVCompressor(None, None)
    print(f"arm: keep={comp.keep} sel={comp.sel} nq={comp.attnq} step={comp.step} norm={comp.norm} "
          f"unit={comp.unit} assets_layers={comp.w.shape[0]}")
    assert comp.sel == "hybrid"

    L, H, n, d = 36, 8, a.n, 128
    g = torch.Generator().manual_seed(0)
    kv = [(torch.randn(1, H, n, d, generator=g), torch.randn(1, H, n, d, generator=g)) for _ in range(L)]
    torch.manual_seed(0)
    q = torch.randn(1, 32, n, d)
    for li in range(L):
        comp.observe_prefill(li, torch.zeros(1, n, 4096), q, kv[li][0], kv[li][1])
    S = torch.stack([comp.seen[li] for li in range(L)]).clone()  # compress() clears self.seen
    obj = comp.compress(kv, [q[:, :, -1:] for _ in range(L)], {"input_ids": torch.zeros(1, n), "context_length": n})

    out = A.KVCompressor(None, None).decompress(obj)
    nbody, ntail = n - A.SINK, min(A.TAIL, n - A.SINK)
    kept = 0
    for li, e in enumerate(out):
        k, v, m = e[0], e[1], e[2]
        assert k.shape == v.shape == (1, H, n, d), k.shape
        assert torch.isfinite(k).all() and torch.isfinite(v).all(), f"layer {li} non-finite"
        assert m.dtype == torch.bool and m.shape == (1, H, n), (m.dtype, m.shape)
        for h in range(H):
            c = int(m[0, h].sum())
            assert m[0, h, :c].all() and not m[0, h, c:].any(), f"layer {li} head {h}: mask is not a prefix"
            assert c >= A.SINK + ntail, f"layer {li} head {h}: sinks or tail dropped ({c})"
        kept += int(m.sum())
    frac = kept / (H * n * len(out))
    body_kept = max(int(round(comp.keep * L * H * nbody)), L * H * ntail)
    expect = (L * H * A.SINK + body_kept) / (L * H * n)
    print(f"1. round trip: {len(out)} layers, finite, mask a prefix, sinks+tail present, rows kept {frac:.4f} "
          f"(expected {expect:.4f}) -> {'OK' if abs(frac - expect) < 0.01 else 'FAIL'}")
    assert abs(frac - expect) < 0.01, (frac, expect)

    hyb = A.unpack_mask(obj["mask"], L * H, nbody).view(L, H, nbody)
    ref, *_ = comp._select_base(S, A.SINK, nbody, ntail)
    cnt_h, cnt_r = hyb.sum(-1), ref.sum(-1)
    same_counts = bool((cnt_h == cnt_r).all())
    jac = int((hyb & ref).sum()) / int((hyb | ref).sum())
    print(f"2. per-cell counts hybrid == kvzap: {same_counts} ({int(cnt_h.sum())} rows, "
          f"per cell {int(cnt_h.min())}..{int(cnt_h.max())}) -> {'OK' if same_counts else 'FAIL'}")
    assert same_counts
    print(f"3. body-row Jaccard hybrid vs kvzap {jac:.3f} -> "
          f"{'OK (order changed)' if jac < 0.95 else 'FAIL (identical sets)'}")
    assert jac < 0.95, jac
    print("ALL OK")


if __name__ == "__main__":
    main()
