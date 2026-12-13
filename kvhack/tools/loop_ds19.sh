#!/bin/bash
# ds r25: the 3:30 answer. Is keep .12 really only ~2 P below the shipped 758 config?
# The 92.14 I had for keep .12 came from r3a's control, which carried KVH_NORM_K=row, and row norm is
# measured negative on LongBench (83.76 vs 89.30) and MRCR. So the clean candidate is keep .12 with no
# row norm, and it has to be compared to 758 inside one job -- cross-job drift is 4.1 P on this same config.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1 k=$2
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$n" KVH_KEEP="$k" KVH_STEP_K=1.6 KVH_STEP_V=1.5 \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n keep=$k"
}
pk ship12 0.20
pk k12 0.12
pk k14 0.14
cd ..
set +e
SB_SETS="${SB_SETS:-r16}" SB_CANDS="ship12=out/ship12 k12=out/k12 k14=out/k14" \
  SB_GPUS="${SB_GPUS:-1}" bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
