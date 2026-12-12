#!/bin/bash
# ds r13: MRCR resolution. The dev slice has only 9 items that ever copy verbatim, so one flip is 5.81 P
# and any step effect under 12 P is unresolvable there. MRCR is 14% of the board and is the binding
# constraint, so the three step arms are re-measured on the MRCR validation set to get more items.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1 sk=$2 sv=$3
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$n" KVH_KEEP=0.12 KVH_STEP_K="$sk" KVH_STEP_V="$sv" KVH_NORM_K=row \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n step=$sk/$sv"
}
pk v16 1.6 1.5
pk v20 2.0 1.9
pk v21 2.1 2.0
cd ..
set +e
SB_SETS="${SB_SETS:-mval}" SB_CANDS="v16=out/v16 v20=out/v20 v21=out/v21" SB_GPUS="${SB_GPUS:-1}" \
  bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
