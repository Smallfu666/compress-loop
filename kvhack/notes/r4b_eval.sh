#!/bin/bash
# r4b: keep .12, ONE arm — KVzap's per-(layer, head) row budget with the prefill attention mass ordering rows
# inside each cell (KVH_SEL=hybrid). Compared against r3a's KVzap control at the identical config and slice
# (P 92.14, ratio 101.96, 26 items, --skip 4 --per-task 2, KVH_KEEP=0.12 KVH_NORM_K=row KVH_ATTNQ=1024).
#
# One arm only: the control is already measured on this exact slice and config, and the arm is the gated
# mechanism, not a parameter sweep. 26 items x ~9 s = 240 s of item time plus one model load, well inside a
# 10-minute allocation.
set -u
cd "$(dirname "$0")/.." || exit 3   # kvhack/
export KVH_STORE=${KVH_STORE:-/work/$USER/.cache/kvh-lowrank}
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
# The RULER slice is already in the HF cache on /work; find it instead of downloading on a compute node.
if [ -z "${KVH_DATA:-}" ]; then
  KVH_DATA=$(ls -d /work/$USER/.cache/huggingface/hub/datasets--simonjegou--ruler/snapshots/*/ 2>/dev/null | head -1)
fi
export KVH_DATA
export KVH_AGNOSTIC=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
BASE=$KVH_STORE/base/${KVH_REV:0:8}/s16.jsonl

echo "=== node $(hostname) $(date -Is)"
PY=""
SP=/opt/sglang/lib/python3.12/site-packages
# The compute image on this partition is bare (25a-hgpn001: python 3.9, no torch) and the sglang image the
# earlier rounds used is gone, so the arm carries its own interpreter: a /work venv, torch 2.14.1+cu130.
for cand in "/work/$USER/ds/r4b/venv/bin/python" python python3 /opt/sglang/bin/python /usr/bin/python3.12 /usr/bin/python3; do
  command -v "$cand" >/dev/null 2>&1 || continue
  if "$cand" -c 'import torch, pyarrow, transformers' >/dev/null 2>&1; then PY=$cand; break; fi
  if [ -d "$SP" ] && PYTHONPATH="$SP${PYTHONPATH:+:$PYTHONPATH}" \
       "$cand" -c 'import torch, pyarrow, transformers' >/dev/null 2>&1; then
    export PYTHONPATH="$SP${PYTHONPATH:+:$PYTHONPATH}"; PY=$cand; break
  fi
done
[ -n "$PY" ] || { echo "no interpreter with torch+pyarrow+transformers"; exit 6; }
echo "=== python $PY ($("$PY" -V 2>&1))"
"$PY" -c 'import torch, transformers, pyarrow; print("torch", torch.__version__, "transformers", transformers.__version__)'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -f "$BASE" ] || { echo "missing identity baseline $BASE"; exit 4; }
[ -f "$KVH_DATA/16384/test-00000-of-00001.parquet" ] || { echo "KVH_DATA wrong: $KVH_DATA"; exit 4; }
mkdir -p out

# Preflight without a model: item set + baseline identity match + the packed candidate's own config.
"$PY" - "$BASE" <<'PY' || exit 5
import sys, hashlib
import harness
from tools.compare import load_rows, match_identities
items = harness.load_items([16384], 2, "kvh", 4)
ident = [dict(id=it["id"], item_hash=harness.item_identity(it)) for it in items]
base = load_rows(sys.argv[1])
match_identities(base, ident)
print(f"preflight ok: {len(items)} items, baseline {len(base)} rows, identity score sum "
      f"{sum(r['score'] for r in base):.2f}")
p = "out/r4b_hybrid12/compress.py"
print("candidate sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())
PY

LEFT=${R4B_BUDGET_S:-600}
echo "=== launching [hybrid] with ${LEFT}s budget, $(date +%H:%M:%S)"
rm -f out/s16_r4b_hybrid12.jsonl out/arm_hybrid.rc
( timeout "$LEFT" "$PY" harness.py out/r4b_hybrid12/compress.py --skip 4 --per-task 2 --lengths 16384 \
    --revision "$KVH_REV" --baseline "$BASE" --out out/s16_r4b_hybrid12.jsonl > out/arm_hybrid.log 2>&1
  echo $? > out/arm_hybrid.rc ) &
wait
echo "=== arm returned rc=$(cat out/arm_hybrid.rc 2>/dev/null || echo none) rows=$(wc -l < out/s16_r4b_hybrid12.jsonl 2>/dev/null || echo 0) $(date +%H:%M:%S)"
grep -E "^SUMMARY" out/arm_hybrid.log | tail -1
tail -5 out/arm_hybrid.log

# Score against the identity baseline, and pair against r3a's KVzap control rows if they are on /work.
"$PY" - "$BASE" <<'PY'
import json, os, glob
base = {r["id"]: r for r in map(json.loads, open(__import__("sys").argv[1]))}
rows = [json.loads(l) for l in open("out/s16_r4b_hybrid12.jsonl")] if os.path.exists("out/s16_r4b_hybrid12.jsonl") else []
run = {r["id"]: r for r in rows}
ids = sorted(run)
if not ids:
    print("no rows"); raise SystemExit
b = sum(base[i]["score"] for i in ids)
s = sum(run[i]["score"] for i in ids)
print(f"hybrid n={len(ids)} P={100*s/b:6.2f} ratio={sum(run[i]['orig'] for i in ids)/sum(run[i]['nbytes'] for i in ids):7.2f}x "
      f"score={s:5.2f}/{b:5.2f} kept={sum(run[i]['kept_frac'] for i in ids)/len(ids):.5f} "
      f"bytes={sum(run[i]['nbytes'] for i in ids)/1e6:.2f}MB t_total={sum(run[i]['t_total'] for i in ids)/len(ids):5.1f}s")
by = {}
for i in ids:
    g = by.setdefault(base[i]["task"], [0.0, 0.0])
    g[0] += run[i]["score"]; g[1] += base[i]["score"]
print("by task: " + " ".join(f"{t}:{100*v[0]/v[1]:.0f}%" for t, v in sorted(by.items())))
# r3a's keep-.12 KVzap control, same slice/config: out/s16_*kvzap12*.jsonl anywhere under /work/$USER/ds
cands = sorted(glob.glob(f"/work/{os.environ.get('USER','')}/ds/*/out/*kvzap12*.jsonl"))
print("control candidates:", cands)
for p in cands:
    ctl = {r["id"]: r for r in map(json.loads, open(p))}
    common = sorted(set(ids) & set(ctl))
    if len(common) < 10:
        continue
    bb = sum(base[i]["score"] for i in common)
    d = sorted(100 * (run[i]["score"] - ctl[i]["score"]) / bb for i in common)
    print(f"paired vs {p} on {len(common)} items: hybrid P={100*sum(run[i]['score'] for i in common)/bb:.2f} "
          f"control P={100*sum(ctl[i]['score'] for i in common)/bb:.2f} "
          f"mean {sum(d)/len(d):+.2f} median {d[len(d)//2]:+.2f} min {d[0]:+.2f} max {d[-1]:+.2f} "
          f"better {sum(x > 0 for x in d)} worse {sum(x < 0 for x in d)} equal {sum(x == 0 for x in d)}")
PY
echo "=== r4b done $(date +%H:%M:%S)"
