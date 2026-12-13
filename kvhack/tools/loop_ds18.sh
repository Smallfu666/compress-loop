#!/bin/bash
# ds r24: cap the per-cell concentration at low keep.
# TRAIN's caveat: at keep .03 the global top-K gives ONE head 14184/16384 tokens (87%) and starves the other
# 287 cells to the forced tail. Every keep-.03 number we have (P 28.44, P 30.03, P 4.13 with coverage) is a
# measurement of that degenerate allocation, not of "3% of rows spread out".
# KVH_CAP=m bounds any single (layer, head) to m x its fair share while keeping the global competition.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1; shift
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --source solutions/v17.py --out-dir "out/$n" KVH_KEEP=0.03 KVH_STEP_K=1.6 KVH_STEP_V=1.5 "$@" \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n $*"
}
pk cap4 KVH_CAP=4
pk cap16 KVH_CAP=16
pk ncap KVH_CAP=0
cd ..
set +e
SB_SETS="${SB_SETS:-r16}" SB_CANDS="cap4=out/cap4 cap16=out/cap16 ncap=out/ncap" \
  SB_GPUS="${SB_GPUS:-1}" bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
