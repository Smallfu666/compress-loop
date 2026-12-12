#!/bin/bash
# r3b: keep .10, three selectors on the s16 dev slice — KVzap control, attention mass, attention x value energy.
#
# Slice: RULER 16384, --skip 4 --per-task 2 = 26 items. This is the controller's own 26-item s16 slice, and it is
# exactly the item set of the identity baseline base/b968826d/s16.jsonl (ids -4 and -5 of all 13 tasks), so no
# baseline rerun is needed. The prereg (notes/r3b.md §2) planned --per-task 1 = 13 items to fit a 12-min cap; r3a's
# own s16 runs then measured the real per-item cost on this GPU (kvzap 6.7 s, v13-attn 8.6 s, v13-mix 8.8 s), which
# makes 26 items x 3 arms 627 s of item time, i.e. ~13.5 min serially with three model loads. Over a 15-min cap.
#
# So the three arms run *concurrently* in this one job, on the one allocated GPU. Memory allows it: r3a measured
# peak 21.6 GB per process at this length, so 3 x 21.6 = 65 GB of the H200's 141 GB. This keeps the 26-item slice
# (the prereg's power) instead of shrinking to 13 items, and it is still one job and one GPU-minute account.
# Consequence to respect when reading the output: t_* per item is contended and is NOT a timing claim. Scores and
# byte counts are unaffected — each arm is its own process with its own model, its own jsonl and its own peak_gb.
set -u
cd "$(dirname "$0")/.." || exit 3   # kvhack/
export KVH_STORE=${KVH_STORE:-/work/$USER/.cache/kvh-lowrank}
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
# The harness builds f"{KVH_DATA}/{L}/test-00000-of-00001.parquet", so this is the snapshot dir, not the length dir.
export KVH_DATA=${KVH_DATA:-/work/$USER/.cache/huggingface/hub/datasets--simonjegou--ruler/snapshots/24adceac8a0e6532936e8d721cd9e9084d2e4686}
export KVH_AGNOSTIC=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
BASE=$KVH_STORE/base/${KVH_REV:0:8}/s16.jsonl

# The login image and the compute image are not the same, and srun exports the submitting shell's environment: a
# bare `python` therefore means whatever the session that submitted happened to have on PATH. Resolve an
# interpreter that can actually import the stack, and print every candidate tried when none can.
echo "=== node $(hostname) $(date -Is) PYTHONPATH=${PYTHONPATH:-unset}"
PY=""
SP=/opt/sglang/lib/python3.12/site-packages
tried=""
for cand in python python3 /opt/sglang/bin/python /opt/sglang/bin/python3 "$HOME/.conda/envs/gpu-byteplane-scan/bin/python" /usr/bin/python3.12 /usr/bin/python3; do
  command -v "$cand" >/dev/null 2>&1 || continue
  if "$cand" -c 'import torch, pyarrow, transformers' >/dev/null 2>&1; then PY=$cand; break; fi
  tried="$tried\n  $cand ($("$cand" -V 2>&1 | tr -d '\n')) plain: $("$cand" -c 'import torch' 2>&1 | tail -1)"
  if [ -d "$SP" ] && PYTHONPATH="$SP${PYTHONPATH:+:$PYTHONPATH}" \
       "$cand" -c 'import torch, pyarrow, transformers' >/dev/null 2>&1; then
    export PYTHONPATH="$SP${PYTHONPATH:+:$PYTHONPATH}"; PY=$cand; break
  fi
done
if [ -z "$PY" ]; then
  echo "no interpreter with torch+pyarrow+transformers. Candidates:$tried"
  echo "--- diagnostics ---"
  echo "which -a python python3: $(which -a python python3 2>/dev/null | tr '\n' ' ')"
  echo "ls /opt: $(ls /opt 2>/dev/null | tr '\n' ' ')"
  echo "sglang site-packages: $(ls -d /opt/sglang/lib/python*/site-packages 2>/dev/null | tr '\n' ' ')"
  exit 6
fi
echo "=== python $PY ($("$PY" -V 2>&1)) PYTHONPATH=${PYTHONPATH:-unset}"
"$PY" -c 'import torch, transformers, pyarrow; print("torch", torch.__version__, "transformers", transformers.__version__, "pyarrow", pyarrow.__version__)'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

[ -f "$BASE" ] || { echo "missing identity baseline $BASE"; exit 4; }
[ -f "$KVH_DATA/16384/test-00000-of-00001.parquet" ] || { echo "KVH_DATA wrong: $KVH_DATA"; exit 4; }
mkdir -p out

# Preflight: item set and baseline match are knowable without a model, and a mismatch must not cost a GPU job.
"$PY" - "$BASE" <<'PY' || exit 5
import sys
import harness
from tools.compare import load_rows, match_identities
items = harness.load_items([16384], 2, "kvh", 4)
ident = [dict(id=it["id"], item_hash=harness.item_identity(it)) for it in items]
base = load_rows(sys.argv[1])
match_identities(base, ident)
print(f"preflight ok: {len(items)} items, baseline {len(base)} rows, identity score sum "
      f"{sum(r['score'] for r in base):.2f}")
PY

DEADLINE=$(( $(date +%s) + ${R3B_BUDGET_S:-780} ))
left=$(( DEADLINE - $(date +%s) ))
ARMS=${R3B_ARMS:-"kvzap attn mix attnpure"}
echo "=== launching arms [$ARMS] concurrently, ${left}s each, $(date +%H:%M:%S)"
for arm in $ARMS; do
  rm -f "out/s16_r3b_${arm}10.jsonl" "out/arm_${arm}.rc"
  (
    timeout "$left" "$PY" harness.py "out/r3b_${arm}10/compress.py" --skip 4 --per-task 2 --lengths 16384 \
        --revision "$KVH_REV" --baseline "$BASE" --out "out/s16_r3b_${arm}10.jsonl" > "out/arm_${arm}.log" 2>&1
    echo $? > "out/arm_${arm}.rc"
  ) &
done
wait
echo "=== all arms returned $(date +%H:%M:%S)"
for arm in $ARMS; do
  rc=$(cat "out/arm_${arm}.rc" 2>/dev/null || echo none)
  rows=$(wc -l < "out/s16_r3b_${arm}10.jsonl" 2>/dev/null || echo 0)
  echo "=== ARM $arm rc=$rc rows=$rows"
  grep -E "^SUMMARY" "out/arm_${arm}.log" | tail -1
done

"$PY" - "$BASE" <<'PY'
import json, os, sys
base = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
arms = ("kvzap", "attn", "mix", "attnpure")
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
    for arm, ref in (("attn", "kvzap"), ("mix", "kvzap"), ("mix", "attn"), ("attnpure", "kvzap")):
        if arm not in runs or ref not in runs:
            continue
        d = [100 * (runs[arm][i]["score"] - runs[ref][i]["score"]) / b for i in ids]
        d.sort()
        print(f"{arm}-{ref}: mean {sum(d)/len(d):+.2f} P, median {d[len(d)//2]:+.2f}, min {d[0]:+.2f}, "
              f"max {d[-1]:+.2f}, items better {sum(x > 0 for x in d)}/{len(d)}, equal {sum(x == 0 for x in d)}")
        by = {}
        for i in ids:
            g = by.setdefault(base[i]["task"], [0.0, 0])
            g[0] += runs[arm][i]["score"] - runs[ref][i]["score"]
            g[1] += 1
        print("    by task: " + " ".join(f"{t}:{100*v[0]/b:+.1f}" for t, v in sorted(by.items())))
PY
echo "=== r3b done $(date +%H:%M:%S)"
