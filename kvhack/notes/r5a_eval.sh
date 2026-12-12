#!/bin/bash
# r5a: keep .12 on the s16 dev slice, three arms of ONE codec (v15, same assets sha 3164217b, same bytes to 0.03%):
#   kvzap  the control -- one global top-K on the raw KVzap score (the shipped rule, r3a measured 92.14);
#   uni    the same KVzap score, but a FIXED .11307 of the free body in every one of the 288 (layer, head) cells;
#   mm     the axis -- the per-cell table solved offline by water-filling so every cell's mass coverage is as equal
#          as the same budget allows (floor .0403 -> .2099 on the proxy).
# uni vs kvzap isolates "no competition"; mm vs uni isolates "the water-filled table".  All three run concurrently
# on the one GPU: scores and byte counts are per-process and unaffected, item time is contended and is not a claim.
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
# (R5A_PY) plus a --target install for whatever that venv lacks (R5A_PYPATH, e.g. pyarrow).
[ -n "${R5A_PYPATH:-}" ] && export PYTHONPATH="$R5A_PYPATH${PYTHONPATH:+:$PYTHONPATH}"
if [ -n "${R5A_PY:-}" ] && can "$R5A_PY"; then PY=$R5A_PY; fi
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

# Pack the three arms here, from the committed tables, so the run is reproducible from the commit alone (the packed
# artifacts are 14 MB each and stay out of git).  Same codec source, same basis, only KVH_KEEPC differs.
"$PY" - <<'PYPACK' || exit 8
import hashlib, json, subprocess, sys, os
alloc = json.load(open("out/r5a_alloc.json"))
f0 = alloc["control_body_frac"]
tables = {"kvzap": None, "uni": ",".join([f"{f0:.5f}"] * 288),
          "mm": ",".join(f"{x:.5f}" for x in alloc["table_maxmin"])}
common = ["--klt", os.environ.get("R5A_KLT", os.environ["KVH_STORE"] + "/klt_v1.pt"),
          "--kvzap", os.environ.get("R5A_KVZAP", os.environ["KVH_STORE"] + "/assets_kvzap.pt"),
          "--unit", "head", "--fit", "all", "--source", "solutions/v15.py"]
base = ["KVH_KEEP=0.12", "KVH_STEP_K=1.6", "KVH_STEP_V=1.5", "KVH_NORM_K=row"]
for arm, tab in tables.items():
    cmd = [sys.executable, "tools/pack_v10.py", *common, "--out-dir", f"out/r5a_{arm}", *base]
    if tab:
        cmd.append("KVH_KEEPC=" + tab)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:]); sys.exit(r.returncode)
    h = hashlib.sha256(open(f"out/r5a_{arm}/compress.py", "rb").read()).hexdigest()
    a = hashlib.sha256(open(f"out/r5a_{arm}/assets.pt", "rb").read()).hexdigest()
    print(f"packed {arm}: compress.py sha256={h} assets sha256={a[:16]}")
PYPACK

DEADLINE=$(( $(date +%s) + ${R5A_BUDGET_S:-700} ))
left=$(( DEADLINE - $(date +%s) ))
ARMS=${R5A_ARMS:-"kvzap uni mm"}
echo "=== launching arms [$ARMS] concurrently, ${left}s each, $(date +%H:%M:%S)"
for arm in $ARMS; do
  rm -f "out/s16_r5a_${arm}.jsonl" "out/arm_r5a_${arm}.rc"
  (
    timeout "$left" "$PY" harness.py "out/r5a_${arm}/compress.py" --skip 4 --per-task 2 --lengths 16384 \
        --revision "$KVH_REV" --baseline "$BASE" --out "out/s16_r5a_${arm}.jsonl" > "out/arm_r5a_${arm}.log" 2>&1
    echo $? > "out/arm_r5a_${arm}.rc"
  ) &
done
wait
echo "=== all arms returned $(date +%H:%M:%S)"
for arm in $ARMS; do
  echo "=== ARM $arm rc=$(cat "out/arm_r5a_${arm}.rc" 2>/dev/null || echo none) rows=$(wc -l < "out/s16_r5a_${arm}.jsonl" 2>/dev/null || echo 0)"
  grep -E "^SUMMARY" "out/arm_r5a_${arm}.log" | tail -2
done

"$PY" - "$BASE" <<'PY'
import json, os, sys
base = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
arms = ("kvzap", "uni", "mm")
runs = {}
for arm in arms:
    p = f"out/s16_r5a_{arm}.jsonl"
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
