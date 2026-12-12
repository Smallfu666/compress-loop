#!/bin/bash
# ds r10: does the coarse-step gain survive on LongBench and MRCR?
# r9a: keep .12, step 2.0/1.9 -> 124.81x at P 92.17 on RULER s16, against 102.06x at 93.04 for 1.6/1.5.
# Row norm flipped sign between RULER and LongBench/MRCR this afternoon, so the step change needs the
# same cross-benchmark treatment before anyone calls it a candidate.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1; shift
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$n" KVH_KEEP=0.12 KVH_STEP_K=2.0 KVH_STEP_V=1.9 "$@" \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n $*"
}
pk s20row KVH_NORM_K=row
pk s20
cd ..
set +e
SB_SETS="${SB_SETS:-lb mrcr}" SB_CANDS="s20row=out/s20row s20=out/s20" SB_GPUS="${SB_GPUS:-1}" \
  bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
