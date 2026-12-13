#!/bin/bash
# r11b: where does the step cliff start at keep .20? Four arms, one knob (K/V step), no row norm.
# Slice: RULER 16384 --skip 2 --per-task 2 = 26 items, every item covered by the cached identity baseline
# r16.jsonl (base_sum 24.20, so 1.0 of score = 4.13 P; a 0.25 task-score step = 1.03 P).
# Arms are passed on the command line so the round can be split across two jobs of two arms each:
#   bash kvhack/notes/r11b_eval.sh r11b_b r11b_c     # anchor + the question (2.0 -> 2.1)
#   bash kvhack/notes/r11b_eval.sh r11b_d r11b_a     # the upper bracket (2.2) + the lower check (1.8)
# The harness flushes one jsonl row per item, so a job cut at the cap still leaves finished items scoreable.
set -x
cd "$(dirname "$0")/.." || exit 3   # kvhack/
export KVH_STORE=${KVH_STORE:-/work/$USER/.cache/kvh-lowrank}
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_AGNOSTIC=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
PY=${KVH_PYTHON:-/work/$USER/ds/r4b/venv/bin/python}

[ $# -ge 1 ] || { echo "usage: r11b_eval.sh <arm> [arm...]"; exit 2; }

"$PY" -V || exit 4
"$PY" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" || exit 4
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || exit 4

if [ -z "${KVH_DATA:-}" ]; then
  KVH_DATA=$(ls -d /work/$USER/.cache/huggingface/hub/datasets--simonjegou--ruler/snapshots/*/ 2>/dev/null | head -1)
fi
export KVH_DATA
test -f "$KVH_DATA/16384/test-00000-of-00001.parquet" || { echo "KVH_DATA wrong: $KVH_DATA"; exit 5; }

BASE=$KVH_STORE/base/${KVH_REV:0:8}
test -f "$BASE/r16.jsonl" || { echo "no cached identity baseline at $BASE/r16.jsonl"; exit 5; }
mkdir -p out

for arm in "$@"; do
  [ -f "out/$arm/compress.py" ] || { echo "missing out/$arm"; exit 6; }
  [ -f "out/$arm/assets.pt" ] || { echo "missing out/$arm/assets.pt"; exit 6; }
  echo "ARM $arm start $(date +%H:%M:%S)"
  "$PY" harness.py "out/$arm/compress.py" --skip 2 --per-task 2 --lengths 16384 \
    --revision "$KVH_REV" --baseline "$BASE/r16.jsonl" --out "out/s16p2_$arm.jsonl" || exit 7
  echo "ARM $arm done $(date +%H:%M:%S)"
done

"$PY" - "$BASE" "$@" <<'PYEOF'
import json, os, sys
base = {r["id"]: r for r in map(json.loads, open(os.path.join(sys.argv[1], "r16.jsonl")))}
arms = sys.argv[2:]
runs = {}
for arm in arms:
    p = f"out/s16p2_{arm}.jsonl"
    if not os.path.exists(p):
        print(f"{arm:8s} MISSING")
        continue
    rows = [json.loads(l) for l in open(p)]
    runs[arm] = {r["id"]: r for r in rows}
    b = sum(base[i]["score"] for i in runs[arm])
    P = 100 * sum(r["score"] for r in rows) / b
    ratio = sum(r["orig"] for r in rows) / sum(r["nbytes"] for r in rows)
    print(f"{arm:8s} n={len(rows)} P={P:.2f} ratio={ratio:.2f}x "
          f"kept={sum(r['kept_frac'] for r in rows)/len(rows):.4f} "
          f"bytes={sum(r['nbytes'] for r in rows)} "
          f"max_t={max(r['t_total'] for r in rows):.1f}s base_sum={b:.2f}")
if len(runs) >= 2:
    ids = sorted(set.intersection(*[set(v) for v in runs.values()]))
    b = sum(base[i]["score"] for i in ids)
    print(f"\npaired on {len(ids)} items, base_sum {b:.2f}, 1.0 score = {100/b:.2f} P")
    ref = "r11b_b" if "r11b_b" in runs else arms[0]
    for arm in arms:
        if arm == ref or arm not in runs:
            continue
        d = [runs[arm][i]["score"] - runs[ref][i]["score"] for i in ids]
        better = sum(1 for x in d if x > 0)
        worse = sum(1 for x in d if x < 0)
        print(f"{arm} - {ref}: {100*sum(d)/b:+.2f} P  better={better} worse={worse} "
              f"equal={len(d)-better-worse}")
    for i in ids:
        print(f"  {i:32s} base={base[i]['score']:.2f} " +
              " ".join(f"{a[5:]}={runs[a][i]['score']:.2f}" for a in arms if a in runs and i in runs[a]))
PYEOF
