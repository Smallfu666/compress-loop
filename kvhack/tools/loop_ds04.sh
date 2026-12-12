#!/bin/bash
# ds r4: map the keep frontier with KVH_NORM_K=row, which is worth +2.4 P (r16+r8) and +8.5 P (s16).
# keep .12 + row-norm reads P 93.38 at 100.2x on r16+r8 and 92.14 at 101.96x on s16. The gate is 95.
# This job prices the next three steps so the owner gets a menu instead of a single point.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1 k=$2
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$n" KVH_KEEP="$k" KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_NORM_K=row \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n keep=$k row-norm"
}
pk k13row 0.13
pk k14row 0.14
pk k15row 0.15
cd ..
set +e
SB_SETS="${SB_SETS:-r16 r8}" SB_CANDS="k13row=out/k13row k14row=out/k14row k15row=out/k15row" \
  SB_GPUS="${SB_GPUS:-1}" bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
