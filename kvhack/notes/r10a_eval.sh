#!/bin/bash
# r10a: the keep x step frontier at 26 items. D (.14, 2.0/1.9) F (.14, 2.2/2.1) E (.16, 2.0/1.9).
# Slice: RULER 16384 --skip 2 --per-task 2 = 26 items, every item covered by the cached identity baseline
# r16.jsonl (26 rows), so P is identity-relative on the same items r3b used for its 26-item control (92.14).
# Arm order D, F, E: D anchors the keep-.14 point at r9a's free step, F is the step leg at D's keep (the clean
# one-knob pair), E is the upper end of the keep leg. The harness flushes one jsonl row per item, so a job cut at
# the 15-minute cap still leaves the finished arms scoreable.
set -x
cd "$(dirname "$0")/.." || exit 3   # kvhack/
export KVH_STORE=${KVH_STORE:-/work/$USER/.cache/kvh-lowrank}
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_AGNOSTIC=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
PY=${KVH_PYTHON:-/work/$USER/ds/r4b/venv/bin/python}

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

for arm in r10a_d r10a_f r10a_e; do
  [ -f "out/$arm/compress.py" ] || { echo "missing out/$arm"; exit 6; }
  [ -f "out/$arm/assets.pt" ] || { echo "missing out/$arm/assets.pt"; exit 6; }
  echo "ARM $arm start $(date +%H:%M:%S)"
  "$PY" harness.py "out/$arm/compress.py" --skip 2 --per-task 2 --lengths 16384 \
    --revision "$KVH_REV" --baseline "$BASE/r16.jsonl" --out "out/s16p2_$arm.jsonl" || exit 7
  echo "ARM $arm done $(date +%H:%M:%S)"
done

"$PY" - "$BASE" <<'PYEOF'
import json, os, sys
base = {r["id"]: r for r in map(json.loads, open(os.path.join(sys.argv[1], "r16.jsonl")))}
arms = ("r10a_d", "r10a_f", "r10a_e")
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
    ref = "r10a_d" if "r10a_d" in runs else arms[0]
    for arm in arms:
        if arm == ref or arm not in runs:
            continue
        d = [runs[arm][i]["score"] - runs[ref][i]["score"] for i in ids]
        better = sum(1 for x in d if x > 0)
        worse = sum(1 for x in d if x < 0)
        print(f"{arm} - {ref}: {100*sum(d)/b:+.2f} P  better={better} worse={worse} equal={len(d)-better-worse}")
    for i in ids:
        print(f"  {i:32s} base={base[i]['score']:.2f} " +
              " ".join(f"{a[5:]}={runs[a][i]['score']:.2f}" for a in arms if a in runs and i in runs[a]))
PYEOF
