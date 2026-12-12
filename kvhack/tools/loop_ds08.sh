#!/bin/bash
# ds r12: the two cheapest ratio sources stacked -- keep .12 at step 2.1/2.0, against 2.0/1.9 in the same job.
# Prices measured today (P per % of ratio): keep .20->.12 = -0.22, step 1.6->2.1 = -0.06, step 2.1->2.2 = -1.25.
# So .12 + 2.1 should land near 155x. The question is whether the step ceiling moves when keep moves.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1 sk=$2 sv=$3; shift 3
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$n" KVH_KEEP=0.12 KVH_STEP_K="$sk" KVH_STEP_V="$sv" "$@" \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n step=$sk/$sv $*"
}
pk k12s21 2.1 2.0 KVH_NORM_K=row
pk k12s20 2.0 1.9 KVH_NORM_K=row
cd ..
set +e
SB_SETS="${SB_SETS:-r16 mrcr}" SB_CANDS="k12s21=out/k12s21 k12s20=out/k12s20" SB_GPUS="${SB_GPUS:-1}" \
  bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
