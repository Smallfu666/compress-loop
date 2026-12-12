#!/bin/bash
# r4b: keep .12, TWO arms on the same items — the KVzap control and KVH_SEL=hybrid (KVzap's per-(layer, head)
# row budget, the prefill attention mass ordering rows inside each cell). Both packed from the same v13.py with
# KVH_KEEP=0.12 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_NORM_K=row KVH_ATTNQ=1024 --unit head --fit all.
#
# 13 items (--per-task 1) and not 26: the first attempt measured 50-83 s per item on this image (t_compress
# 13.5 s of it, from the per-cell Python loop in the selector), so 26 items x 2 arms cannot fit the 15-minute
# per-job cap. Pairing the two arms inside one job is what the drop_if needs; the absolute P is then on 13
# items, not on r3a's 26, so the paired difference is the claim and the absolute is an estimate.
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
# The compute image on this partition is bare (25a-hgpn001: python 3.9, no torch) and the sglang image the
# earlier rounds used is gone, so the arm carries its own interpreter: a /work venv, torch 2.14.1+cu130.
PY=""
for cand in "/work/$USER/ds/r4b/venv/bin/python" python python3 /opt/sglang/bin/python /usr/bin/python3.12 /usr/bin/python3; do
  command -v "$cand" >/dev/null 2>&1 || continue
  if "$cand" -c 'import torch, pyarrow, transformers' >/dev/null 2>&1; then PY=$cand; break; fi
done
[ -n "$PY" ] || { echo "no interpreter with torch+pyarrow+transformers"; exit 6; }
echo "=== python $PY ($("$PY" -V 2>&1))"
"$PY" -c 'import torch, transformers, pyarrow; print("torch", torch.__version__, "transformers", transformers.__version__)'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -f "$BASE" ] || { echo "missing identity baseline $BASE"; exit 4; }
[ -f "$KVH_DATA/16384/test-00000-of-00001.parquet" ] || { echo "KVH_DATA wrong: $KVH_DATA"; exit 4; }
mkdir -p out

# Preflight without a model: item set + baseline identity match + both candidates' hashes.
"$PY" - "$BASE" <<'PRE'
import sys, hashlib
import harness
from tools.compare import load_rows, match_identities
items = harness.load_items([16384], 1, "kvh", 4)
ident = [dict(id=it["id"], item_hash=harness.item_identity(it)) for it in items]
base = load_rows(sys.argv[1])
match_identities(base, ident)
print(f"preflight ok: {len(items)} items, baseline {len(base)} rows, identity score sum "
      f"{sum(r['score'] for r in base):.2f}")
for arm in ("kvzap", "hybrid"):
    p = f"out/r4b_{arm}12/compress.py"
    print(arm, "sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())
PRE

LEFT=${R4B_BUDGET_S:-700}
ARMS=${R4B_ARMS:-"kvzap hybrid"}
echo "=== launching [$ARMS] with ${LEFT}s budget, $(date +%H:%M:%S)"
for arm in $ARMS; do
  rm -f "out/s16_r4b_${arm}12.jsonl" "out/arm_${arm}.rc"
  ( timeout "$LEFT" "$PY" harness.py "out/r4b_${arm}12/compress.py" --skip 4 --per-task 1 --lengths 16384 \
      --revision "$KVH_REV" --baseline "$BASE" --out "out/s16_r4b_${arm}12.jsonl" > "out/arm_${arm}.log" 2>&1
    echo $? > "out/arm_${arm}.rc" ) &
done
wait
echo "=== arms returned $(date +%H:%M:%S)"
for arm in $ARMS; do
  rows=$(grep -c "" "out/s16_r4b_${arm}12.jsonl" 2>/dev/null || echo 0)
  echo "=== ARM $arm rc=$(cat "out/arm_${arm}.rc" 2>/dev/null || echo none) rows=$rows"
  grep -E "^SUMMARY" "out/arm_${arm}.log" | tail -1
done

"$PY" - "$BASE" <<'SCORE'
import json, os, sys
base = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
arms = os.environ.get("R4B_ARMS", "kvzap hybrid").split()
runs = {}
for arm in arms:
    p = f"out/s16_r4b_{arm}12.jsonl"
    if os.path.exists(p):
        rows = [json.loads(l) for l in open(p)]
        if rows:
            runs[arm] = {r["id"]: r for r in rows}
if not runs:
    print("no rows")
    raise SystemExit
for arm, run in runs.items():
    ids = sorted(run)
    b = sum(base[i]["score"] for i in ids)
    s = sum(run[i]["score"] for i in ids)
    ratio = sum(run[i]["orig"] for i in ids) / sum(run[i]["nbytes"] for i in ids)
    print(f"{arm:7s} n={len(ids):2d} P={100*s/b:6.2f} ratio={ratio:7.2f}x score={s:5.2f}/{b:5.2f} "
          f"kept={sum(run[i]['kept_frac'] for i in ids)/len(ids):.5f} "
          f"bytes={sum(run[i]['nbytes'] for i in ids)/1e6:.2f}MB "
          f"t_total={sum(run[i]['t_total'] for i in ids)/len(ids):5.1f}s "
          f"t_compress={sum(run[i]['t_compress'] for i in ids)/len(ids):5.1f}s")
    by = {}
    for i in ids:
        g = by.setdefault(base[i]["task"], [0.0, 0.0])
        g[0] += run[i]["score"]
        g[1] += base[i]["score"]
    print("        by task: " + " ".join(f"{t}:{100*v[0]/v[1]:.0f}%" for t, v in sorted(by.items())))
common = set.intersection(*[set(r) for r in runs.values()]) if len(runs) > 1 else set()
if "kvzap" in runs and "hybrid" in runs and common:
    ids = sorted(common)
    b = sum(base[i]["score"] for i in ids)
    d = sorted(100 * (runs["hybrid"][i]["score"] - runs["kvzap"][i]["score"]) / b for i in ids)
    print(f"--- paired on {len(ids)} items (identity score sum {b:.2f}) ---")
    print(f"hybrid P={100*sum(runs['hybrid'][i]['score'] for i in ids)/b:.2f} "
          f"kvzap P={100*sum(runs['kvzap'][i]['score'] for i in ids)/b:.2f}")
    print(f"hybrid-kvzap: mean {sum(d)/len(d):+.2f} P median {d[len(d)//2]:+.2f} min {d[0]:+.2f} max {d[-1]:+.2f} "
          f"better {sum(x > 0 for x in d)} worse {sum(x < 0 for x in d)} equal {sum(x == 0 for x in d)}")
    print("per item hybrid/kvzap: " + " ".join(f"{i.replace('16384-', '')}:{int(runs['hybrid'][i]['score'])}/"
                                               f"{int(runs['kvzap'][i]['score'])}" for i in ids))
SCORE
echo "=== r4b done $(date +%H:%M:%S)"
