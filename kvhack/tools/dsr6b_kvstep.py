"""ds-r6b CPU probe: should K and V use different *steps* at the same keep?

Runs the real codec (kvhack/solutions/v10.py, unmodified) on captured/generic4k.pt at keep .12 with the
KVzap row set taken from out/attn_kvzap_4k.pt, sweeping KVH_STEP_K and KVH_STEP_V.  K and V are separable
in this codec (one shared keep mask from the scores, per-kind step, per-kind group ids 0-24 / 25-49, no
joint state), so one run gives the K point at its step and the V point at its step; a grid of runs therefore
yields both rate-distortion curves.

Per run it records, per kind:
  bits/row   exact rANS cost of that kind's symbol stream (tcoder.encode on the dumped symbols, NGRP=50)
  rel        v10's own KVH_LOG relative squared error in the original coordinates (err/den over kept rows)
  err        absolute squared error in the original coordinates
and the archive's total serialized bytes (the judge's unit).

Usage (one process, several pairs, KV loaded once):
  uv run --frozen python kvhack/tools/dsr6b_kvstep.py --kv $KV/generic4k.pt \
      --assets kvhack/out/r4b_kvzap12/assets.pt --scores <r1a>/out/attn_kvzap_4k.pt \
      --keep 0.12 --normk 0 --pairs 1.0:1.0,1.3:1.3,1.6:1.6,2.0:2.0,2.5:2.5,1.6:1.5 --out /tmp/x.json
"""
import argparse
import io
import json
import os
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.join(HERE, "..", "solutions")
sys.path.insert(0, SOL)
import v10  # noqa: E402
import tcoder  # noqa: E402

NGRP = 50


def kind_bytes(block, kind):
    """Exact rANS cost of one kind's symbols, over all layers."""
    qs, gs = [], []
    for (layer, k), rec in sorted(block.items()):
        if k != kind:
            continue
        qs.append(rec["q"].long())
        gs.append(rec["group"].long())
    if not qs:
        return 0, 0
    q, g = torch.cat(qs), torch.cat(gs)
    blob = tcoder.encode(q, g, NGRP)
    return v10._nbytes(blob), int(q.numel())


def run_one(kv, scores, keep, step_k, step_v, normk, assets, tailstep=0.5, logpath=None, dumppath=None):
    os.environ["KVH_ASSETS"] = assets
    os.environ["KVH_KEEP"] = str(keep)
    os.environ["KVH_STEP_K"] = str(step_k)
    os.environ["KVH_STEP_V"] = str(step_v)
    os.environ["KVH_TAILSTEP"] = str(tailstep)
    os.environ["KVH_NORM_K"] = normk
    os.environ["KVH_LOG"] = logpath
    os.environ["KVH_DUMP"] = dumppath
    c = v10.KVCompressor(None, None)
    c.seen = {li: scores[li] for li in range(len(kv))}
    obj = c.compress(kv, None, {"input_ids": None, "context_length": kv[0][0].shape[2], "query_window": 1})
    with open(logpath) as f:
        stats = json.loads(f.read().strip().splitlines()[-1])
    with io.BytesIO() as buf:
        torch.save(obj, buf)
        archive = buf.tell()
    out = dict(keep=keep, step_k=step_k, step_v=step_v, norm_k=normk, tailstep=tailstep,
               archive_bytes=archive, rans_bytes=stats["rans"], mask_bytes=stats["mask"],
               ms_bytes=stats["ms"], sink_bytes=stats["sink"], kept=stats["kept"],
               rel_k=stats["rel_k"], rel_v=stats["rel_v"], n=stats["n"])
    del obj
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--keep", type=float, default=0.12)
    ap.add_argument("--normk", default="0")
    ap.add_argument("--tailstep", type=float, default=0.5)
    ap.add_argument("--pairs", default="1.0:1.0,1.3:1.3,1.6:1.6,2.0:2.0,2.5:2.5,1.6:1.5")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="")
    ap.add_argument("--tag", default="r6b")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    kv = torch.load(a.kv, map_location="cpu", weights_only=False)["layers"]
    sc = torch.load(a.scores, map_location="cpu", weights_only=False)["kvzap"].float()
    tmp = tempfile.mkdtemp(prefix="dsr6b_")
    logpath = os.path.join(tmp, "parts.jsonl")
    rows = []
    for i, pair in enumerate(a.pairs.split(",")):
        sk, sv = (float(x) for x in pair.split(":"))
        dpath = os.path.join(tmp, f"dump-{i}.pt")
        if os.path.exists(dpath):
            os.remove(dpath)
        r = run_one(kv, sc, a.keep, sk, sv, a.normk, a.assets, a.tailstep, logpath, dpath)
        block = torch.load(dpath, map_location="cpu", weights_only=False)["blocks"]
        kb, kn = kind_bytes(block, "K")
        vb, vn = kind_bytes(block, "V")
        del block
        os.remove(dpath)
        r.update(k_bytes=kb, v_bytes=vb, k_syms=kn, v_syms=vn,
                 k_bits_per_sym=kb * 8 / max(kn, 1), v_bits_per_sym=vb * 8 / max(vn, 1))
        rows.append(r)
        print(json.dumps({k: r[k] for k in ("step_k", "step_v", "norm_k", "archive_bytes", "k_bytes",
                                            "v_bytes", "rel_k", "rel_v")}), flush=True)
    out = dict(kv=os.path.basename(a.kv), assets=a.assets, scores=a.scores, keep=a.keep, norm_k=a.normk,
               tailstep=a.tailstep, threads=a.threads, rows=rows)
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
