#!/bin/bash
# r3a: paired dev eval at keep .12 on the s16 dev slice -- KVzap control vs measured attention mass.
# Runs on the GPU compute node through dsrun; the uncompressed identity baseline is the cached one under
# $KVH_STORE/base/<rev8>/s16.jsonl, so only the candidates run.
# Arm order is the one that keeps the primary comparison safe if the allocation ends early.
set -x
cd "$(dirname "$0")/.." || exit 3   # kvhack/
export KVH_STORE=${KVH_STORE:-/work/$USER/.cache/kvh-lowrank}
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_AGNOSTIC=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1

python -V || exit 4
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" || exit 4
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || exit 4

# The RULER slice is already in the HF cache on /work; find it instead of downloading on a compute node.
if [ -z "${KVH_DATA:-}" ]; then
  KVH_DATA=$(ls -d /work/$USER/.cache/huggingface/hub/datasets--simonjegou--ruler/snapshots/*/ 2>/dev/null | head -1)
fi
export KVH_DATA
test -f "$KVH_DATA/16384/test-00000-of-00001.parquet" || { echo "KVH_DATA wrong: $KVH_DATA"; exit 5; }

BASE=$KVH_STORE/base/${KVH_REV:0:8}
test -f "$BASE/s16.jsonl" || { echo "no cached identity baseline at $BASE/s16.jsonl"; exit 5; }
mkdir -p out

for arm in v13_kvzap v13_attn v13_mix; do
  [ -f "out/$arm/compress.py" ] || { echo "missing out/$arm"; exit 6; }
  echo "ARM $arm start $(date +%H:%M:%S)"
  python harness.py out/$arm/compress.py --skip 4 --per-task 2 --lengths 16384 \
    --revision $KVH_REV --out out/s16_$arm.jsonl || exit 7
  echo "ARM $arm done $(date +%H:%M:%S)"
done

python - "$BASE" <<'PY'
import json, os, sys
base = {r["id"]: r for r in map(json.loads, open(os.path.join(sys.argv[1], "s16.jsonl")))}
print(f"base: {len(base)} items, score_sum {sum(r['score'] for r in base.values()):.2f}")
for arm in ("v13_kvzap", "v13_attn", "v13_mix"):
    p = f"out/s16_{arm}.jsonl"
    if not os.path.exists(p):
        print(f"{arm:9s} MISSING"); continue
    run = {r["id"]: r for r in map(json.loads, open(p))}
    bad = [i for i in run if base.get(i, {}).get("item_hash") != run[i]["item_hash"]]
    assert not bad, f"item mismatch: {bad[:3]}"
    P = 100 * sum(r["score"] for r in run.values()) / sum(base[i]["score"] for i in run)
    ratio = sum(r["orig"] for r in run.values()) / sum(r["nbytes"] for r in run.values())
    tmax = max(r["t_total"] for r in run.values())
    kept = sum(r["kept_frac"] for r in run.values()) / len(run)
    print(f"{arm:9s} n={len(run)} P={P:.2f} ratio={ratio:.2f}x kept={kept:.4f} max_t={tmax:.1f}s")
PY
