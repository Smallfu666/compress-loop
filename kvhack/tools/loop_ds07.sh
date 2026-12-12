#!/bin/bash
# ds r11: the step trade in the region where MRCR is safe (keep .20), measured on all three board sets.
# r10a calibrated the dev slice: the shipped artifact reads 62.60x/94.01 dev against 62.49x/97.82 official,
# so dev is 3.8 P pessimistic. keep .12 + step 2.0/1.9 is 124.81x at dev 92.17, but MRCR reads 74.97 there.
# MRCR is 14% of the board and collapses fastest, so the question is whether the same step trade survives at .20.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1 k=$2; shift 2
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$n" KVH_KEEP="$k" "$@" \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n keep=$k $*"
}
pk ctrl20 0.20 KVH_STEP_K=1.6 KVH_STEP_V=1.5
pk s20_20 0.20 KVH_STEP_K=2.0 KVH_STEP_V=1.9
pk s24_20 0.20 KVH_STEP_K=2.4 KVH_STEP_V=2.3
cd ..
set +e
SB_SETS="${SB_SETS:-r16 lb mrcr}" SB_CANDS="ctrl20=out/ctrl20 s20_20=out/s20_20 s24_20=out/s24_20" \
  SB_GPUS="${SB_GPUS:-1}" bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
