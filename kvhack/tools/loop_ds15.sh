#!/bin/bash
# ds r21: coverage-guaranteed selection at keep .03.
# CTRL validated the ruler: KVzap @ 25% reads P 99.59 against an official 99.85, and a random selector
# at the same keep reads 19.21, so the instrument sees both success and failure. Our collapse is between
# keep .06 (77.39) and keep .03 (30.03), while the leaderboard holds 95.93 at .03.
# SC3's diagnosis: at keep .12 the median position is held by 31 of 288 (layer, head) cells; at .03 that
# thins to ~7. v16 adds KVH_SELMODE=coverage, which keeps each position's top-k cells so every position
# is represented, instead of letting a few high-scoring positions take the whole budget.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1; shift
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --source solutions/v16.py --out-dir "out/$n" KVH_KEEP=0.03 KVH_STEP_K=1.6 KVH_STEP_V=1.5 "$@" \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n $*"
}
pk cov03 KVH_SELMODE=coverage
pk glob03 KVH_SELMODE=global
# cov06 dropped: the account has 29.75 SU left and the 3-arm job was refused
cd ..
set +e
SB_SETS="${SB_SETS:-r16}" SB_CANDS="cov03=out/cov03 glob03=out/glob03" \
  SB_GPUS="${SB_GPUS:-1}" bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
