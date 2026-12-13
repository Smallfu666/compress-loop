"""r5a CPU guard: the three packed arms are byte-neutral and differ only in which rows they keep.

No model, no eval data.  For a fake 36x8xn cache it checks, per arm: round trip is finite and returns every layer,
each head's mask is a prefix with the sinks and the forced tail present, the kept-row total matches the control's
within 0.2%, and the per-cell kept counts equal ntail + round(f_cell * free) of the baked table.  Then it compares
the control's row set against the water-filled one: Jaccard must be well below 1 or the comparison is vacuous.

Usage: python notes/r5a_guard.py [--n 400]
"""
import argparse
import importlib.util
import json
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARMS = ("kvzap", "uni", "mm")


def load(path):
    spec = importlib.util.spec_from_file_location("cand_" + os.path.basename(os.path.dirname(path)), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1600)
    ap.add_argument("--out", default=os.path.join(ROOT, "out/r5a_guard.json"))
    a = ap.parse_args()
    n = a.n
    L, H, d = 36, 8, 128
    g = torch.Generator().manual_seed(0)
    kv = [(torch.randn(1, H, n, d, generator=g), torch.randn(1, H, n, d, generator=g)) for _ in range(L)]
    q = torch.randn(1, 32, n, d)

    mods, comps, objs, masks = {}, {}, {}, {}
    res = {"n": n, "arms": {}}
    for arm in ARMS:
        m = load(os.path.join(ROOT, f"out/r5a_{arm}/compress.py"))
        c = m.KVCompressor(None, None)
        torch.manual_seed(1)
        for li in range(L):
            c.observe_prefill(li, torch.zeros(1, n, 4096), q, kv[li][0], kv[li][1])
        obj = c.compress(kv, [q[:, :, -1:] for _ in range(L)], {"input_ids": torch.zeros(1, n), "context_length": n})
        out = m.KVCompressor(None, None).decompress(obj)
        kept = 0
        nbody = n - m.SINK
        free = nbody - m.TAIL
        cnts = []
        for li, e in enumerate(out):
            k, v = e[0], e[1]
            assert k.shape == v.shape and k.shape[:2] == (1, H) and k.shape[2] == n and k.shape[3] == d, k.shape
            assert torch.isfinite(k).all() and torch.isfinite(v).all(), f"{arm} layer {li} non-finite"
            mk = e[2]
            assert mk.dtype == torch.bool and mk.shape == (1, H, n), (mk.dtype, mk.shape)
            for h in range(H):
                ccount = int(mk[0, h].sum())
                assert mk[0, h, :ccount].all() and not mk[0, h, ccount:].any(), f"{arm} {li},{h} not a prefix"
                assert ccount >= m.SINK + min(m.TAIL, nbody), f"{arm} {li},{h} lost sinks/tail ({ccount})"
                if arm != "kvzap":
                    want = min(nbody, m.TAIL + int(round(c.keepc[li * H + h] * free)))
                    assert ccount - m.SINK == want, f"{arm} {li},{h}: kept {ccount - m.SINK}, table says {want}"
                cnts.append(ccount - m.SINK)
            kept += int(mk.sum())
        frac = kept / (H * n * L)
        nbytes = len(torch.save(obj, __import__("io").BytesIO()).getvalue()) if False else None
        import io
        buf = io.BytesIO(); torch.save(obj, buf)
        res["arms"][arm] = dict(kept_frac=round(frac, 5), archive_tensor_bytes=buf.tell(),
                                body_rows_per_cell_min=min(cnts), body_rows_per_cell_max=max(cnts),
                                compress_py=os.path.join(f"out/r5a_{arm}/compress.py"))
        mods[arm], comps[arm], objs[arm] = m, c, obj
        print(f"{arm:6s} kept_frac={frac:.5f} archive={buf.tell()} body/cell=[{min(cnts)},{max(cnts)}] "
              f"mean {sum(cnts) / len(cnts):.1f}")

    # Byte neutrality belongs to the operating point the table was solved for (n = 16384), not to this small fake
    # cache: at n=400 the forced tail is larger than the control's whole budget.  Check it analytically there.
    n16 = 16384
    nb16 = n16 - 4
    ctl = int(round(0.12 * L * H * nb16))
    for arm in ARMS:
        c = comps[arm]
        ta = mods[arm].TAIL
        if c.keepc is None:
            got = ctl
        else:
            got = sum(min(nb16, ta + int(round(x * (nb16 - ta)))) for x in c.keepc)
        res["arms"][arm]["predicted_16k_rows"] = got
        res["arms"][arm]["predicted_16k_kept_frac"] = round(got / (H * n16 * L), 5)
    preds = [res["arms"][x]["predicted_16k_rows"] for x in ARMS]
    drift = (max(preds) - min(preds)) / preds[0]
    print(f"byte neutrality at n=16384 (analytic): rows {preds}, spread {drift * 100:.3f}% -> "
          f"{'OK' if drift < 0.002 else 'FAIL'}")
    assert drift < 0.002, preds
    print(f"small-cache kept_frac {[res['arms'][x]['kept_frac'] for x in ARMS]} (structure only, not bytes)")

    def body_mask(arm):
        m = mods[arm]
        return m.unpack_mask(objs[arm]["mask"], L * H, n - m.SINK).view(L, H, n - m.SINK)

    base = body_mask("kvzap")
    for arm in ("uni", "mm"):
        o = body_mask(arm)
        jac = int((base & o).sum()) / int((base | o).sum())
        res["arms"][arm]["jaccard_vs_control"] = round(jac, 4)
        print(f"body-row Jaccard {arm} vs kvzap {jac:.4f} -> {'OK (different sets)' if jac < 0.95 else 'FAIL'}")
        assert jac < 0.95, jac
    # the two per-cell arms must differ from each other too, or the table does nothing
    jac = int((body_mask("uni") & body_mask("mm")).sum()) / int((body_mask("uni") | body_mask("mm")).sum())
    res["jaccard_uni_vs_mm"] = round(jac, 4)
    print(f"body-row Jaccard uni vs mm {jac:.4f} -> {'OK' if jac < 0.9 else 'FAIL (table is a no-op)'}")
    assert jac < 0.9, jac
    res["verdict"] = "all arms round-trip, are byte-neutral to 0.2%, carry the baked table exactly, keep different rows"
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(res["verdict"])


if __name__ == "__main__":
    main()
