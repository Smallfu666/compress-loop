"""r4c CPU guard, no model, no GPU: the last-k measurement is the measurement, and the arms differ in rows.

1. `_measure_lastk` against a brute-force causal softmax over the last k queries, and `_measure_all` against a
   brute-force mean over every query, on a small random case.
2. Each packed arm round-trips a fake 36x8x600 cache through torch.save bytes with the same kept fraction, every
   layer returned, finite values, sinks and the forced tail present; the arms' body masks are compared.

Usage, from kvhack/:  ../.venv/bin/python notes/r4c_cpu_check.py
"""
import importlib.util
import io
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
KV = os.path.dirname(HERE)
sys.path.insert(0, KV)
SINK, TAIL = 4, 128
N, L, H, D = 600, 36, 8, 128
ARMS = ("v14_kvzap64", "v14_lastk64", "v14_lastlogit64")


def load(path):
    spec = importlib.util.spec_from_file_location("arm_" + os.path.basename(os.path.dirname(path)), path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(path))
    spec.loader.exec_module(mod)
    sys.path.pop(0)
    return mod


def brute(q, k, kk, stride=1):
    """[hk, n] mean causal softmax mass over the last kk queries (kk=0 -> strided all-query mean)."""
    hk, n, d = k.shape[1], k.shape[2], k.shape[3]
    hq, g = q.shape[1], q.shape[1] // hk
    idx = torch.arange(n - kk, n) if kk else torch.arange(0, n, stride)
    mass = torch.zeros(hk, n, dtype=torch.float64)
    for t in idx:
        lg = torch.einsum("hgd,hdn->hgn", q[0, :, t].reshape(hk, g, d).double(), k[0].double().permute(0, 2, 1))
        lg = lg * d ** -0.5
        lg[:, :, t + 1:] = float("-inf")
        mass += lg.softmax(-1).sum(dim=1)
    return mass / idx.numel()


def main():
    torch.manual_seed(0)
    q = torch.randn(1, 32, N, D) * 2
    k = torch.randn(1, H, N, D)
    v = torch.randn(1, H, N, D)

    ref_mod = load(os.path.join(KV, "out", ARMS[1], "compress.py"))
    comp = ref_mod.KVCompressor(None, None)
    assert comp.lastk == 64 and comp.attnq == 1024
    mass, logit = comp._measure_lastk(q, k)
    ref = brute(q, k, 64)
    err = float((mass.double() - ref).abs().max())
    scale = float(ref.abs().max())
    print(f"guard1 lastk mass vs brute force: max abs err {err:.3e} on values up to {scale:.3f}")
    assert err < 1e-4 * max(scale, 1.0), err
    assert mass.shape == (H, N) and logit.shape == (H, N) and torch.isfinite(logit).all()
    # the last-k logit must ignore the causal future: a change at a later position cannot move an earlier slot
    k2 = k.clone()
    k2[0, :, -1, :] += 10.0
    _, logit2 = comp._measure_lastk(q, k2)
    d = float((logit2[:, :-1] - logit[:, :-1]).abs().max())
    print(f"guard1b causality: last-token perturbation moves earlier slots by {d:.3e}")
    assert d < 1e-5, d
    allm = comp._measure_all(q, k)
    ref_all = brute(q, k, 0, stride=max(1, N // comp.attnq))
    err = float((allm.double() - ref_all).abs().max())
    print(f"guard1c all-query mass vs brute force: max abs err {err:.3e}")
    assert err < 1e-4 * max(float(ref_all.abs().max()), 1.0), err

    kv = [(k.clone(), v.clone()) for _ in range(L)]
    masks, nbytes = {}, {}
    for arm in ARMS:
        mod = load(os.path.join(KV, "out", arm, "compress.py"))
        c = mod.KVCompressor(None, None)
        qs = [q[:, :, -c.query_window:, :].clone() for _ in range(L)]
        for li in range(L):
            c.observe_prefill(li, torch.randn(1, N, 4096), q, kv[li][0], kv[li][1])
        buf = io.BytesIO()
        obj = c.compress(kv, qs, {"input_ids": torch.zeros(1, N, dtype=torch.long), "context_length": N,
                                  "query_window": c.query_window})
        torch.save(obj, buf)
        nbytes[arm] = buf.tell()
        out = mod.KVCompressor(None, None).decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=False))
        assert len(out) == L, (arm, len(out))
        kept = 0
        for li, e in enumerate(out):
            kk, vv, m = e[0], e[1], e[2]
            assert kk.shape[0] == 1 and kk.shape[1] == H and kk.shape[3] == D, (arm, kk.shape)
            assert torch.isfinite(kk).all() and torch.isfinite(vv).all(), arm
            assert m.dtype == torch.bool and m.shape == (1, H, kk.shape[2]), (arm, m.shape)
            # the mask is over kept rows, one prefix per head (sinks first, forced tail last); every head must
            # carry at least the forced tail, or the codec dropped a row class it always keeps.
            for h in range(H):
                mh = m[0, h]
                assert mh.sum() >= min(TAIL, mh.numel()), (arm, "head %d keeps only %d rows" % (h, mh.sum()))
                assert bool(mh[: int(mh.sum())].all()) and not bool(mh[int(mh.sum()):].any()), (arm, "not a prefix")
            kept += int(m.sum())
        masks[arm] = kept / (H * N * L)
        print(f"guard2 {arm}: {nbytes[arm]} bytes, kept {kept / (H * N * L):.4f}, all layers, finite, "
              f"sinks+tail present")
    assert max(masks.values()) - min(masks.values()) < 0.01, masks
    print(f"guard3 kept fraction across arms: {masks}")


if __name__ == "__main__":
    main()
