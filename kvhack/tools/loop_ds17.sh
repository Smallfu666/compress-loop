#!/bin/bash
# ds r23: the corner we never measured -- low keep at very coarse steps.
# At keep .05, 1 bit/value is 320x and 1.5 bits is 213x; at keep .03 the same two are 533x and 355x.
# Every step sweep we ran was at keep .12-.20, where the cliff sits at 2.2. At keep .05 a row is worth more,
# so coarser steps may be affordable -- that is the untested side of the row/bit exchange.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1 sk=$2 sv=$3
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$n" KVH_KEEP=0.05 KVH_STEP_K="$sk" KVH_STEP_V="$sv" \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n step=$sk/$sv"
}
pk k05s16 1.6 1.5
pk k05s24 2.4 2.3
pk k05s32 3.2 3.0
pk k05s40 4.0 3.8
cd ..
set +e
SB_SETS="${SB_SETS:-r16}" SB_CANDS="k05s16=out/k05s16 k05s24=out/k05s24 k05s32=out/k05s32 k05s40=out/k05s40" \
  SB_GPUS="${SB_GPUS:-1}" bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
