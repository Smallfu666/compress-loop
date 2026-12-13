#!/bin/bash
# ds r26: the knob nobody turned. #758's assets.pt is 100,763,271 bytes -- the full 100 MiB budget --
# while every candidate this session packed with --unit head uses 14.7 MB. pack_v10 --unit layer gives a
# per-layer 1024-wide basis (36x2x1024x1024 int8 = 75.5 MB), which with the 4.7 MB KVzap scorer lands at
# the size 758 actually ships. If that is the difference between local 89.9 and official 97.8, it is the
# cheapest 8 points on the table.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1 u=$2 k=$3
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit "$u" --fit all --out-dir "out/$n" KVH_KEEP="$k" KVH_STEP_K=1.6 KVH_STEP_V=1.5 \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n unit=$u keep=$k assets=$(stat -c%s out/$n/assets.pt)"
}
pk L20 0.20 layer
pk H20 0.20 head
cd ..
set +e
SB_SETS="${SB_SETS:-r16}" SB_CANDS="L20=out/L20 H20=out/H20" SB_GPUS="${SB_GPUS:-1}" \
  bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
