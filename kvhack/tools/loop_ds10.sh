#!/bin/bash
# ds r16: the missing number for the safe candidate -- MRCR at keep .18 with step 2.0/1.9.
# r13a: keep .18 + 2.0/1.9 is 86.82x with LB 115.97 and RULER 89.46, which is +38.9% ratio over 758 at the
# same LongBench. Its board row assumed MRCR 84.55 without measuring it; keep .20 reads 99.26 and keep .12
# reads 84.55, so this single number decides whether the candidate is above or below the gate.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1 k=$2 sk=$3 sv=$4
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$n" KVH_KEEP="$k" KVH_STEP_K="$sk" KVH_STEP_V="$sv" \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n keep=$k step=$sk/$sv"
}
pk a18 0.18 2.0 1.9
pk b18 0.18 2.2 2.1
pk a16 0.16 2.0 1.9
cd ..
set +e
SB_SETS="${SB_SETS:-mrcr mval}" SB_CANDS="a18=out/a18 b18=out/b18 a16=out/a16" SB_GPUS="${SB_GPUS:-1}" \
  bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
