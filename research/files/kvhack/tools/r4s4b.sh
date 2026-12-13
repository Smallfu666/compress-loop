#!/bin/bash
# r4-s4 job 2: ref20's selection untouched (per (layer, head), keep .20, tail 128 forced, 4-bit sink) with its own
# fitted per-head basis truncated to rank R.  R = 128 is the reference codec, so arm a is the control that says the
# structure reproduces ref20; the rest buy ratio by dropping the lowest-variance coordinates instead of coarsening the
# step.  No token is dropped in any arm.
set -uo pipefail
mkdir -p out
KEEP=/work/$USER/p1-pca145
REV=b968826d9c46dd6066d109eabc6255188de91218
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KVH_DATA=$KEEP/ruler
export KVH_STEP_K=2.4 KVH_STEP_V=2.2 KVH_TAILSTEP=0.5 KVH_KEEP=0.20

# ref20's assets, packed in the job from the public-text fit already in the node cache (f10_run2.sh does the same):
# nothing is shipped, and the sha256 printed below must be the panel's 3164217bd617...
STORE=${KVH_STORE:-${XDG_CACHE_HOME:?}/kvh-lowrank}
test -f "$STORE/klt_v1.pt" -a -f "$STORE/assets_kvzap.pt" || { echo "GATE store missing in $STORE"; exit 4; }
python kvhack/tools/pack_v10.py --klt "$STORE/klt_v1.pt" --kvzap "$STORE/assets_kvzap.pt" --unit head --fit all \
  --out-dir out/cand > out/pack.log 2>&1 || { tail -5 out/pack.log; echo PACK_FAILED; exit 6; }
tail -1 out/pack.log
export KVH_ASSETS=$PWD/out/cand/assets.pt
sha256sum "$KVH_ASSETS"

C=kvhack/solutions/r4s4b.py
echo "== codec and assets =="
ls -l "$C" "$KVH_ASSETS" || { echo MISSING_INPUT; exit 1; }
python - "$C" <<'PY' || { echo SPEC_FAILED; exit 1; }
import importlib.util, sys
print("spec", importlib.util.spec_from_file_location("r4s4b_probe", sys.argv[1]))
PY

run() { n=$1; lens=$2; base=$3; shift 3
  echo "== $n lens=$lens $* $(date +%H:%M:%S) =="
  env "$@" python kvhack/harness.py "$C" --lengths $lens --per-task 1 --skip 8 --revision $REV \
    --out out/$n.jsonl ${base:+--baseline $base} > out/$n.log 2>&1
  rc=$?
  echo "RUN $n rc=$rc rows=$(wc -l < out/$n.jsonl 2>/dev/null || echo 0) $(date +%H:%M:%S)"
  tail -1 out/$n.log | cut -c1-240
}

# $1 = "rank" (default) or "step".  The rank sweep answered its question (blackboard 23:05: truncation is poison,
# R=64 already loses 4 items at 124x), so the second mode is the one direction in this family still unmeasured:
# ref20's selection untouched, no truncation, only a coarser step -- unbiased noise instead of a fixed subspace bias.
WHICH=${1:-rank}
if [ "$WHICH" = step ]; then
  # ref20 is K2.4/V2.2; the multipliers are the controller's 1.5x/2x/2.5x/3x, most informative (2x) first
  run s_x20_16k 16384 "" KVH_S4B_R=0 KVH_STEP_K=4.8 KVH_STEP_V=4.4
  run s_x15_16k 16384 "" KVH_S4B_R=0 KVH_STEP_K=3.6 KVH_STEP_V=3.3
  run s_x25_16k 16384 "" KVH_S4B_R=0 KVH_STEP_K=6.0 KVH_STEP_V=5.5
  run s_x30_16k 16384 "" KVH_S4B_R=0 KVH_STEP_K=7.2 KVH_STEP_V=6.6
  echo "== 4k identity =="
  python kvhack/harness.py kvhack/solutions/identity.py --lengths 4096 --per-task 1 --skip 8 --revision $REV \
    --out out/ident_4k.jsonl > out/ident_4k.log 2>&1
  echo "IDENT4K rc=$? rows=$(wc -l < out/ident_4k.jsonl) $(date +%H:%M:%S)"
  run s_x20_4k 4096 out/ident_4k.jsonl KVH_S4B_R=0 KVH_STEP_K=4.8 KVH_STEP_V=4.4
  python - <<'PY2'
import glob, json, os
for f in sorted(glob.glob("out/s_*.jsonl")):
    r = [json.loads(l) for l in open(f)]
    if not r: continue
    s = sum(x["score"] for x in r)
    print(f"{os.path.basename(f)[:-6]:14s} items {len(r):2d} score {s:5.2f}/{len(r)} "
          f"ratio {sum(x['orig'] for x in r)/sum(x['nbytes'] for x in r):7.1f} "
          f"B/token {sum(x['nbytes'] for x in r)/sum(x['n'] for x in r):6.0f} "
          f"lost {','.join(x['task'] for x in r if x['score'] < 0.999)}")
PY2
  echo R4S4B_STEP_DONE
  exit 0
fi

# --- 16k: most informative first (R=32 is the predicted 300x point, R=0 is the control)
run b_r32_16k  16384 "" KVH_S4B_R=32
run a_r128_16k 16384 "" KVH_S4B_R=0
run c_r64_16k  16384 "" KVH_S4B_R=64
run d_r40_16k  16384 "" KVH_S4B_R=40
run e_r24_16k  16384 "" KVH_S4B_R=24
run f_r16_16k  16384 "" KVH_S4B_R=16

echo "== 4k identity =="
python kvhack/harness.py kvhack/solutions/identity.py --lengths 4096 --per-task 1 --skip 8 --revision $REV \
  --out out/ident_4k.jsonl > out/ident_4k.log 2>&1
echo "IDENT4K rc=$? rows=$(wc -l < out/ident_4k.jsonl) $(date +%H:%M:%S)"

run b_r32_4k 4096 out/ident_4k.jsonl KVH_S4B_R=32
run c_r64_4k 4096 out/ident_4k.jsonl KVH_S4B_R=64

echo "== arms =="
python - <<'PY'
import glob, json, os
for f in sorted(glob.glob("out/[a-f]_*.jsonl")):
    r = [json.loads(l) for l in open(f)]
    if not r:
        continue
    s = sum(x["score"] for x in r)
    ratio = sum(x["orig"] for x in r) / sum(x["nbytes"] for x in r)
    bpt = sum(x["nbytes"] for x in r) / sum(x["n"] for x in r)
    lost = [f"{x['task']}" for x in r if x["score"] < 0.999]
    print(f"{os.path.basename(f)[:-6]:14s} items {len(r):2d} score {s:5.2f}/{len(r)} ratio {ratio:7.1f} "
          f"B/token {bpt:6.0f} max_t {max(x['t_total'] for x in r):5.1f}s peak {max(x['peak_gb'] for x in r):5.1f}GB "
          f"lost {len(lost)}: {','.join(lost)}")
PY
echo R4S4B_DONE
