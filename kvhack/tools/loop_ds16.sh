#!/bin/bash
# ds r22: the 4pm deliverable, measured properly. The same 758 config reads 94.01 in one job and 89.88 in
# another, so a 4.1 P job-to-job drift swamps any cross-job comparison. This puts the shipped config and the
# step-2.0 variant in ONE job, so the only number that matters is the within-job paired difference.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1 sk=$2 sv=$3
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$n" KVH_KEEP=0.20 KVH_STEP_K="$sk" KVH_STEP_V="$sv" \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n step=$sk/$sv"
}
pk ship 1.6 1.5
pk s20 2.0 1.9
cd ..
set +e
SB_SETS="${SB_SETS:-r16}" SB_CANDS="ship=out/ship s20=out/s20" SB_GPUS="${SB_GPUS:-1}" \
  bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
