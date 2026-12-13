#!/bin/bash
# r2a: paired dev eval of the per-head recalibrated KVzap score at keep .12, on the s16 dev slice.
# Identity baseline is the cached one under $KVH_STORE/base/<rev8>/s16.jsonl, so only two arms run.
set -x
cd "$(dirname "$0")/.." || exit 3   # kvhack/
export KVH_STORE=${KVH_STORE:-/work/$USER/.cache/kvh-lowrank}
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_AGNOSTIC=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export KVH_DATA=${KVH_DATA:-$(HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as d; print(d('simonjegou/ruler', repo_type='dataset', revision='24adceac8a0e6532936e8d721cd9e9084d2e4686', allow_patterns=['16384/*']))")}
test -f "$KVH_DATA/16384/test-00000-of-00001.parquet" || { echo "KVH_DATA wrong: $KVH_DATA"; exit 4; }
export HF_HUB_OFFLINE=1
BASE=$KVH_STORE/base/${KVH_REV:0:8}
mkdir -p out
for arm in kvzap12 hnorm12; do
  [ -f out/$arm/compress.py ] || { echo "missing out/$arm"; exit 5; }
  python harness.py out/$arm/compress.py --skip 4 --per-task 2 --lengths 16384 \
    --revision $KVH_REV --out out/s16_$arm.jsonl || exit 6
  echo "ARM $arm done $(date +%H:%M:%S)"
done
python - "$BASE" <<'PY'
import json, os, sys
base = {r["id"]: r for r in map(json.loads, open(os.path.join(sys.argv[1], "s16.jsonl")))}
for arm in ("kvzap12", "hnorm12"):
    p = f"out/s16_{arm}.jsonl"
    if not os.path.exists(p):
        print(arm, "MISSING"); continue
    run = {r["id"]: r for r in map(json.loads, open(p))}
    assert all(run[i]["item_hash"] == base[i]["item_hash"] for i in run), "item mismatch"
    n = len(run)
    P = 100 * sum(r["score"] for r in run.values()) / sum(base[i]["score"] for i in run)
    ratio = sum(r["orig"] for r in run.values()) / sum(r["nbytes"] for r in run.values())
    tmax = max(r["t_total"] for r in run.values())
    print(f"{arm:10s} n={n} P={P:.2f} ratio={ratio:.2f}x max_t={tmax:.1f}s")
PY
