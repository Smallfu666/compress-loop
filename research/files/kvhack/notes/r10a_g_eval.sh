#!/bin/bash
# r10a arm G: the SHIPPED config (keep .20, 1.6/1.5, row-norm K) on the same 26 dev items as D/F/E.
# Why: the contest gate (P >= 95) is scored on the public 30, where this artifact reads 97.82 at 62.49x.
# Measuring it on this slice is the only way to map dev P to official P, and therefore the only way to read
# whether D (108.28x, dev 91.12) or r9a's B (124.81x, dev 92.17) would clear the gate.
set -x
cd "$(dirname "$0")/.." || exit 3
export KVH_STORE=${KVH_STORE:-/work/$USER/.cache/kvh-lowrank}
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_AGNOSTIC=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
PY=${KVH_PYTHON:-/work/$USER/ds/r4b/venv/bin/python}
if [ -z "${KVH_DATA:-}" ]; then
  KVH_DATA=$(ls -d /work/$USER/.cache/huggingface/hub/datasets--simonjegou--ruler/snapshots/*/ 2>/dev/null | head -1)
fi
export KVH_DATA
BASE=$KVH_STORE/base/${KVH_REV:0:8}
test -f "$BASE/r16.jsonl" || { echo "no baseline"; exit 5; }
mkdir -p out
"$PY" harness.py "out/r10a_g/compress.py" --skip 2 --per-task 2 --lengths 16384 \
  --revision "$KVH_REV" --baseline "$BASE/r16.jsonl" --out "out/s16p2_r10a_g.jsonl" || exit 7
"$PY" - "$BASE" <<'PYEOF'
import json, os, sys
base = {r["id"]: r for r in map(json.loads, open(os.path.join(sys.argv[1], "r16.jsonl")))}
rows = [json.loads(l) for l in open("out/s16p2_r10a_g.jsonl")]
b = sum(base[r["id"]] for r in rows)
print(f"r10a_g n={len(rows)} P={100*sum(r['score'] for r in rows)/b:.2f} "
      f"ratio={sum(r['orig'] for r in rows)/sum(r['nbytes'] for r in rows):.2f}x base_sum={b:.2f}")
PYEOF
