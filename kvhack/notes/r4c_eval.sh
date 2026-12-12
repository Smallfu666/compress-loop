#!/bin/bash
# r4c: keep .12, three selectors on the s16 dev slice — KVzap control, last-64-query attention mass, and the
# last-64-query mean pre-softmax logit (the "absolute" variant that is not a per-query softmax and so is free to
# rank one (layer, head) above another).  Same codec, same assets (sha 3164217b), same 26 items, same bytes.
#
# The three arms run CONCURRENTLY on the one allocated GPU: r3b measured ~21.6 GB peak per process at this length,
# so three is ~65 GB of 141 GB.  Item time is contended and is not a timing claim; scores and byte counts are not
# affected (each arm is its own process, model, jsonl and peak_gb).
#
# The lastk arm carries KVH_R4C_PROBE=1: on its first item it also measures the all-query mass on the same prefill
# and prints the Spearman/Jaccard table (R4C_PROBE <json>), so the gate and the eval cost one job.
set -u
cd "$(dirname "$0")/.." || exit 3   # kvhack/
export KVH_STORE=${KVH_STORE:-/work/$USER/.cache/kvh-lowrank}
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_DATA=${KVH_DATA:-/work/$USER/.cache/huggingface/hub/datasets--simonjegou--ruler/snapshots/24adceac8a0e6532936e8d721cd9e9084d2e4686}
export KVH_AGNOSTIC=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
BASE=$KVH_STORE/base/${KVH_REV:0:8}/s16.jsonl

# The login image and the compute image are not the same; resolve an interpreter that can import the stack.
# The sglang image is not on every node and its site-packages path differs, so try every python on the node both
# plain and with each /opt site-packages directory on PYTHONPATH.
PY=""
can() { "$1" -c 'import torch, transformers, pyarrow' >/dev/null 2>&1; }
# A caller-supplied interpreter wins: the GB200 nodes carry no torch at all, so the only way in is a /work venv
# (R4C_PY) plus a --target install for whatever that venv lacks (R4C_PYPATH, e.g. pyarrow).
[ -n "${R4C_PYPATH:-}" ] && export PYTHONPATH="$R4C_PYPATH${PYTHONPATH:+:$PYTHONPATH}"
if [ -n "${R4C_PY:-}" ] && can "$R4C_PY"; then PY=$R4C_PY; fi
SPS=$(ls -d /opt/*/lib/python3*/site-packages 2>/dev/null)
CANDS="python python3 $(ls /opt/*/bin/python3 2>/dev/null) $(ls "$HOME"/.conda/envs/*/bin/python 2>/dev/null) \
  $(ls /usr/bin/python3.* 2>/dev/null) $(ls /work/$USER/*/venv/bin/python 2>/dev/null)"
[ -n "$PY" ] || for cand in $CANDS; do
  command -v "$cand" >/dev/null 2>&1 || continue
  if can "$cand"; then PY=$cand; break; fi
  for sp in $SPS; do
    if PYTHONPATH="$sp${PYTHONPATH:+:$PYTHONPATH}" can "$cand"; then
      export PYTHONPATH="$sp${PYTHONPATH:+:$PYTHONPATH}"; PY=$cand; break 2
    fi
  done
done
if [ -z "$PY" ]; then
  echo "no interpreter with torch+pyarrow+transformers on $(hostname)"
  echo "candidates: $CANDS"; echo "site-packages: $SPS"
  echo "which -a python python3: $(which -a python python3 2>/dev/null | tr '\n' ' ')"
  echo "ls /opt: $(ls /opt 2>/dev/null | tr '\n' ' ')"
  for cand in $CANDS; do
    command -v "$cand" >/dev/null 2>&1 && echo "  $cand ($("$cand" -V 2>&1 | tr -d '\n')): $("$cand" -c 'import torch' 2>&1 | tail -1)"
  done
  exit 6
fi
[ -n "$PY" ] || { echo "no interpreter with torch+pyarrow+transformers on $(hostname)"; exit 6; }
echo "=== node $(hostname) $(date -Is) python $PY ($("$PY" -V 2>&1))"
"$PY" -c 'import torch, transformers, pyarrow; print("torch", torch.__version__, "transformers", transformers.__version__)'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || exit 4
[ -f "$BASE" ] || { echo "missing identity baseline $BASE"; exit 4; }
mkdir -p out

# Preflight without a model: the item set and the baseline must match, and a mismatch must not cost a GPU job.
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

DEADLINE=$(( $(date +%s) + ${R4C_BUDGET_S:-780} ))
left=$(( DEADLINE - $(date +%s) ))
ARMS=${R4C_ARMS:-"kvzap lastk lastlogit"}
echo "=== launching arms [$ARMS] concurrently, ${left}s each, $(date +%H:%M:%S)"
for arm in $ARMS; do
  rm -f "out/s16_r4c_${arm}12.jsonl" "out/arm_r4c_${arm}.rc"
  (
    timeout "$left" "$PY" harness.py "out/v14_${arm}64/compress.py" --skip 4 --per-task 2 --lengths 16384 \
        --revision "$KVH_REV" --baseline "$BASE" --out "out/s16_r4c_${arm}12.jsonl" > "out/arm_r4c_${arm}.log" 2>&1
    echo $? > "out/arm_r4c_${arm}.rc"
  ) &
done
wait
echo "=== all arms returned $(date +%H:%M:%S)"
for arm in $ARMS; do
  echo "=== ARM $arm rc=$(cat "out/arm_r4c_${arm}.rc" 2>/dev/null || echo none) rows=$(wc -l < "out/s16_r4c_${arm}12.jsonl" 2>/dev/null || echo 0)"
  grep -E "^R4C_PROBE|^SUMMARY" "out/arm_r4c_${arm}.log" | tail -2
done

"$PY" - "$BASE" <<'PY'
import json, os, sys
base = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
arms = ("kvzap", "lastk", "lastlogit")
runs = {}
for arm in arms:
    p = f"out/s16_r4c_{arm}12.jsonl"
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
    print(f"{arm:9s} n={len(ids):2d} P={100*s/b:6.2f} ratio={ratio:7.2f}x score={s:5.2f}/{b:5.2f} "
          f"kept={sum(run[i]['kept_frac'] for i in ids)/len(ids):.4f} "
          f"t_compress={sum(run[i]['t_compress'] for i in ids)/len(ids):4.1f}s")
if len(runs) > 1 and common:
    ids = sorted(common)
    b = sum(base[i]["score"] for i in ids)
    print(f"--- paired on {len(ids)} common items (identity score sum {b:.2f}) ---")
    ref = runs.get("kvzap")
    for arm in arms:
        if arm not in runs:
            continue
        s = sum(runs[arm][i]["score"] for i in ids)
        d = "" if ref is None else f" vs kvzap {100*(s - sum(ref[i]['score'] for i in ids))/b:+.2f}"
        print(f"{arm:9s} P={100*s/b:6.2f}{d}")
PY
