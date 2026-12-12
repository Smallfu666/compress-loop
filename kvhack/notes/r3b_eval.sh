#!/bin/bash
# r3b: keep .10, three selectors on the s16 dev slice — KVzap control, attention mass, attention x value energy.
#
# Slice: RULER 16384, --skip 4 --per-task 1 = 13 items, i.e. the first half of the controller's 26-item s16 slice
# (same ids: load_items takes items[skip:skip+per_task] of each task's shuffled list).
# Why not --per-task 2: the controller's own s16_keep12.jsonl measures 12.4 s/item (prefill 1.2 + compress 4.2 +
# decompress 1.9 + decode 5.1), so 26 items x 3 arms is 16-20 min of item time, over the 12-min job cap. 13 items
# x 3 arms is 8-10 min and every arm still sees the same items, which is what the comparison needs.
# Arm order is deliberate: the control first, then the axis, then the secondary mix arm, each under a timeout taken
# from the shared deadline, so a slow arm cannot take the whole budget from the next one.
set -u
cd "$(dirname "$0")/.." || exit 3   # kvhack/
export KVH_STORE=${KVH_STORE:-/work/$USER/.cache/kvh-lowrank}
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_DATA=${KVH_DATA:-/work/$USER/.cache/huggingface/hub/datasets--simonjegou--ruler/snapshots/24adceac8a0e6532936e8d721cd9e9084d2e4686/16384}
export KVH_AGNOSTIC=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
BASE=$KVH_STORE/base/${KVH_REV:0:8}/s16.jsonl
[ -f "$BASE" ] || { echo "missing identity baseline $BASE"; exit 4; }
[ -f "$KVH_DATA/test-00000-of-00001.parquet" ] || { echo "KVH_DATA wrong: $KVH_DATA"; exit 4; }
mkdir -p out
DEADLINE=$(( $(date +%s) + ${R3B_BUDGET_S:-600} ))
for arm in kvzap attn mix; do
  left=$(( DEADLINE - $(date +%s) ))
  if [ "$left" -lt 60 ]; then echo "ARM $arm SKIPPED: ${left}s left of the budget"; continue; fi
  echo "=== ARM $arm start $(date +%H:%M:%S) budget ${left}s"
  timeout "$left" python harness.py "out/r3b_${arm}10/compress.py" --skip 4 --per-task 1 --lengths 16384 \
      --revision "$KVH_REV" --baseline "$BASE" --out "out/s16_r3b_${arm}10.jsonl" > "out/arm_${arm}.log" 2>&1
  rc=$?
  grep -E "^SUMMARY" "out/arm_${arm}.log" | tail -1
  echo "=== ARM $arm rc=$rc $(date +%H:%M:%S) rows=$(wc -l < "out/s16_r3b_${arm}10.jsonl" 2>/dev/null || echo 0)"
done
python - "$BASE" <<'PY'
import json, os, sys
base = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
arms = ("kvzap", "attn", "mix")
runs = {}
for arm in arms:
    p = f"out/s16_r3b_{arm}10.jsonl"
    if os.path.exists(p):
        rows = [json.loads(l) for l in open(p)]
        if rows:
            runs[arm] = {r["id"]: r for r in rows}
common = set.intersection(*[set(r) for r in runs.values()]) if runs else set()
print(f"items: baseline={len(base)} " + " ".join(f"{a}={len(runs[a])}" for a in arms if a in runs)
      + f" common={len(common)}")
for arm, run in runs.items():
    ids = sorted(run)
    b = sum(base[i]["score"] for i in ids)
    s = sum(run[i]["score"] for i in ids)
    ratio = sum(run[i]["orig"] for i in ids) / sum(run[i]["nbytes"] for i in ids)
    t = sum(run[i]["t_total"] for i in ids) / len(ids)
    print(f"{arm:6s} n={len(ids):2d} P={100*s/b:6.2f} ratio={ratio:7.2f}x score={s:5.2f}/{b:5.2f} "
          f"t_total={t:5.1f}s compress={sum(run[i]['t_compress'] for i in ids)/len(ids):4.1f}s "
          f"decompress={sum(run[i]['t_decompress'] for i in ids)/len(ids):4.1f}s "
          f"kept={sum(run[i]['kept_frac'] for i in ids)/len(ids):.4f} "
          f"bytes={sum(run[i]['nbytes'] for i in ids)/1e6:.2f}MB")
if len(runs) > 1 and common:
    ids = sorted(common)
    b = sum(base[i]["score"] for i in ids)
    print(f"--- paired on {len(ids)} common items (identity score sum {b:.2f}) ---")
    for arm in arms:
        if arm not in runs:
            continue
        s = sum(runs[arm][i]["score"] for i in ids)
        print(f"{arm:6s} P={100*s/b:6.2f}")
    if "kvzap" in runs:
        for arm in ("attn", "mix"):
            if arm not in runs:
                continue
            d = [100 * (runs[arm][i]["score"] - runs["kvzap"][i]["score"]) / b for i in ids]
            d.sort()
            mean = sum(d) / len(d)
            print(f"{arm}-kvzap: mean {mean:+.2f} P, median {d[len(d)//2]:+.2f}, min {d[0]:+.2f}, max {d[-1]:+.2f}, "
                  f"items better {sum(x > 0 for x in d)}/{len(d)}, equal {sum(x == 0 for x in d)}")
PY
echo "=== r3b done $(date +%H:%M:%S)"
