#!/bin/bash
# ds-r2 controller measurement: finish the keep curve on r8 and s16 (keep .15 and .10).
# Answers one question: at keep .15 / .12 / .10, what does P actually do?
# Everything else is held at the 663 config (unit head, K1.6/V1.5, no row norm, same basis).
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"

if [ ! -s "$KVH_STORE/klt_v1.pt" ] || [ ! -s "$KVH_STORE/assets_kvzap.pt" ]; then
  echo "store missing at $KVH_STORE; building it first"
  bash kvhack/tools/probe_klt.sh || { echo "probe_klt failed"; exit 6; }
fi

cd kvhack
pk() { local n=$1 k=$2; shift 2
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$n" KVH_KEEP="$k" KVH_STEP_K=1.6 KVH_STEP_V=1.5 "$@" \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n keep=$k"
}
# keep20 measured on r16, r8, s16
pk keep15 0.15
# keep12 measured on r16, r8, s16
pk keep10 0.10
cd ..

set +e
SB_SETS="${SB_SETS:-r8 s16}" \
SB_CANDS="${SB_CANDS:-keep15=out/keep15 keep10=out/keep10}" \
SB_GPUS="${SB_GPUS:-1}" bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
