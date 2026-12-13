#!/bin/bash
# r7a: three arms at matched archive bytes (108.2x payload-equal on the 16k capture) on the 13-item s16 slice.
# Slice --skip 2 --per-task 1: one item per RULER task, every item already covered by the cached identity baseline
# r16.jsonl (the 26-item --skip 2 --per-task 2 run), so the denominator is measured rather than derived.
# Arm order A, B, C: if the 15-minute allocation cuts the job short, the primary comparison (B vs A) is complete.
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

for arm in r7a_a r7a_b r7a_c; do
  [ -f "out/$arm/compress.py" ] || { echo "missing out/$arm"; exit 6; }
  echo "ARM $arm start $(date +%H:%M:%S)"
  "$PY" harness.py "out/$arm/compress.py" --skip 2 --per-task 1 --lengths 16384 \
    --revision "$KVH_REV" --baseline "$BASE/r16.jsonl" --out "out/s16p1_$arm.jsonl" || exit 7
  echo "ARM $arm done $(date +%H:%M:%S)"
done

"$PY" - "$BASE" <<'PYEOF'
import json, os, sys
base = {r["id"]: r for r in map(json.loads, open(os.path.join(sys.argv[1], "r16.jsonl")))}
arms = ("r7a_a", "r7a_b", "r7a_c")
runs = {}
for arm in arms:
    p = f"out/s16p1_{arm}.jsonl"
    if not os.path.exists(p):
        print(f"{arm:7s} MISSING")
        continue
    rows = [json.loads(l) for l in open(p)]
    runs[arm] = {r["id"]: r for r in rows}
    ids = list(runs[arm])
    b = sum(base[i]["score"] for i in ids)
    P = 100 * sum(r["score"] for r in rows) / b
    ratio = sum(r["orig"] for r in rows) / sum(r["nbytes"] for r in rows)
    print(f"{arm:7s} n={len(rows)} P={P:.2f} ratio={ratio:.2f}x "
          f"kept={sum(r['kept_frac'] for r in rows)/len(rows):.4f} "
          f"max_t={max(r['t_total'] for r in rows):.1f}s base_sum={b:.2f}")
if len(runs) == len(arms):
    ids = sorted(set.intersection(*[set(v) for v in runs.values()]))
    b = sum(base[i]["score"] for i in ids)
    print(f"\npaired on {len(ids)} items, base_sum {b:.2f}, 1.0 score = {100/b:.2f} P")
    for arm in arms[1:]:
        d = [runs[arm][i]["score"] - runs["r7a_a"][i]["score"] for i in ids]
        dp = 100 * sum(d) / b
        better = sum(1 for x in d if x > 0)
        worse = sum(1 for x in d if x < 0)
        print(f"{arm} - r7a_a: {dp:+.2f} P  items better={better} worse={worse} equal={len(d)-better-worse}")
    d = [runs["r7a_c"][i]["score"] - runs["r7a_b"][i]["score"] for i in ids]
    print(f"r7a_c - r7a_b: {100*sum(d)/b:+.2f} P")
    for i in ids:
        print(f"  {i:32s} base={base[i]['score']:.2f} " +
              " ".join(f"{a}={runs[a][i]['score']:.2f}" for a in arms))
PYEOF
