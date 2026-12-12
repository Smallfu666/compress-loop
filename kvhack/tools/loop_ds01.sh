#!/bin/bash
# ds-r1 controller measurement: the quality-vs-keep curve at the current 663 codec.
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
pk keep20 0.20
pk keep15 0.15
pk keep12 0.12
pk keep10 0.10
cd ..

set +e
SB_SETS="${SB_SETS:-r16}" \
SB_CANDS="keep20=out/keep20 keep15=out/keep15 keep12=out/keep12 keep10=out/keep10" \
SB_GPUS="${SB_GPUS:-2}" bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
