#!/bin/bash
# ds r3: does the K row-norm that r3a used by default hold at keep .12 on the other two slices?
# My earlier keep curve had no row norm; r3a's control (keep .12 + KVH_NORM_K=row) read 92.14 on s16
# against 83.62 without it. That 8.5 P is bigger than every mechanism we tested today, so it needs
# the same three-slice treatment before anything is called a candidate.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1 k=$2; shift 2
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$n" KVH_KEEP="$k" KVH_STEP_K=1.6 KVH_STEP_V=1.5 "$@" \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n keep=$k $*"
}
pk k12row 0.12 KVH_NORM_K=row
pk k12   0.12
cd ..
set +e
SB_SETS="${SB_SETS:-r16 r8}" SB_CANDS="k12row=out/k12row k12=out/k12" SB_GPUS="${SB_GPUS:-1}" \
  bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
