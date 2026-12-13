"""r7a CPU gate: exact packed bytes and kept fraction for a (keep, step) grid, no model, no eval data.

The three arms of this round differ only in KVH_KEEP and the K/V steps, so the ratio each one will show on a dev
item is set by (kept rows) x (bits per kept value).  This script runs the real codec -- solutions/v10.py, unmodified --
on the public 16k captured KV with the shipped KVzap scores, and reports the exact torch.save size of the archive,
so a step can be tuned to make two arms land on the same ratio before any GPU time is spent.

    .venv/bin/python kvhack/notes/r7a_cpu.py --keep 0.12 --stepk 1.6 --stepv 1.5 [--keep 0.06 ...] --out /tmp/r7a.json

Bytes scale with the number of kept rows and are close to length-independent per row, so measuring at n=16384 gives
the ratio an item of that length would show.  The eval items are 16k (RULER 16384), which is why the 16k capture is
used instead of the 4k one.
"""
import argparse
import importlib.util
import io
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
KVH = os.path.join(HERE, "..")
CAP = os.environ.get("KVH_CAPTURED", "")  # directory holding generic16k.pt, e.g. $KVH_STORE/../captured


def load_solution(path):
    spec = importlib.util.spec_from_file_location("v10_probe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", default=os.path.join(CAP, "generic16k.pt"),
                    help="captured KV file; default $KVH_CAPTURED/generic16k.pt")
    ap.add_argument("--scores", default=os.path.join(KVH, "out", "attn_kvzap_16k.pt"))
    ap.add_argument("--assets", default=os.path.join(KVH, "out", "kvzap12", "assets.pt"))
    ap.add_argument("--keep", action="append", type=float, required=True)
    ap.add_argument("--stepk", action="append", type=float, required=True)
    ap.add_argument("--stepv", action="append", type=float, required=True)
    ap.add_argument("--tailstep", default="0.5")
    ap.add_argument("--normk", default="row")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert len(a.keep) == len(a.stepk) == len(a.stepv), "give one --stepk/--stepv per --keep"
    torch.set_num_threads(a.threads)

    os.environ["KVH_ASSETS"] = a.assets
    d = torch.load(a.kv, map_location="cpu", weights_only=True)
    kv = [(k, v) for k, v in d["layers"]]
    n = kv[0][0].shape[2]
    scores = torch.load(a.scores, map_location="cpu", weights_only=True)["kvzap"]
    assert scores.shape == (len(kv), kv[0][0].shape[1], n), (scores.shape, len(kv), n)
    orig = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)
    print(f"capture {os.path.basename(a.kv)} n={n} layers={len(kv)} orig={orig} B ({orig / 2**30:.2f} GiB)")

    mod = load_solution(os.path.join(KVH, "solutions", "v10.py"))
    rows = []
    for keep, sk, sv in zip(a.keep, a.stepk, a.stepv):
        os.environ.update(KVH_KEEP=str(keep), KVH_STEP_K=str(sk), KVH_STEP_V=str(sv),
                          KVH_TAILSTEP=a.tailstep, KVH_NORM_K=a.normk)
        log = f"/tmp/r7a_parts_{keep}_{sk}_{sv}.jsonl"
        if os.path.exists(log):
            os.remove(log)
        os.environ["KVH_LOG"] = log
        t0 = time.time()
        comp = mod.KVCompressor(None, None)
        comp.seen = {l: scores[l].clone() for l in range(len(kv))}
        obj = comp.compress(kv, None, {"context_length": n, "query_window": 0})
        buf = io.BytesIO()
        torch.save(obj, buf)
        nbytes = buf.tell()
        t1 = time.time()
        dec = comp.decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=False))
        kept = 0
        finite = True
        for i, e in enumerate(dec):
            k, v = e[0], e[1]
            assert k.shape[1] == 8 and k.shape[3] == 128, k.shape
            finite = finite and bool(torch.isfinite(k).all() and torch.isfinite(v).all())
            kept += int(e[2].sum()) if len(e) == 3 and e[2] is not None else 8 * k.shape[2]
        parts = {}
        if os.path.exists(log):
            parts = json.loads(open(log).read().strip().splitlines()[-1])
        t2 = time.time()
        rec = dict(keep=keep, step_k=sk, step_v=sv, nbytes=nbytes, ratio=orig / nbytes,
                   kept_frac=kept / (8 * n * len(dec)),
                   bits_per_value=nbytes * 8 / (kept * 128 * 2),  # archive bits per coded value, K+V
                   finite=finite, t_compress=round(t1 - t0, 1), t_decode=round(t2 - t1, 1),
                   parts={k: parts.get(k) for k in ("rans", "mask", "ms", "sink", "rn", "other", "kept")},
                   rel_k=parts.get("rel_k"), rel_v=parts.get("rel_v"))
        rows.append(rec)
        print(json.dumps(rec))
    os.environ.pop("KVH_LOG", None)
    with open(a.out, "w") as f:
        json.dump(dict(capture=a.kv, scores=a.scores, assets=a.assets, n=n, orig=orig, rows=rows), f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
