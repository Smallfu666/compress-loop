#!/bin/bash
# ds r18: the decisive ruler measurement. keep .18 (our best) against keep .03 (the leaderboard's
# operating point: 343.80x = 429 B/token = 3.1% keep at 1.5 bits). 65 items, not 26, so the paired
# difference has a usable interval.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1 k=$2
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$n" KVH_KEEP="$k" KVH_STEP_K=2.0 KVH_STEP_V=1.9 \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n keep=$k"
}
pk k18 0.18
pk k03 0.03
cd ..
set +e
SB_SETS="${SB_SETS:-r16}" SB_CANDS="k18=out/k18 k03=out/k03" SB_GPUS="${SB_GPUS:-1}" \
  bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
