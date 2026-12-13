#!/bin/bash
# ds r19: PILOT for the ruler. Codex's sample-size formula is n = (2.802*s_D/5)^2, and we do not
# know s_D. This measures it on a SMALL real difference (step 2.0 vs 2.1 at keep .18), because s_D
# for a small effect is the one that governs our power to detect +5 P, not s_D for a 59 P collapse.
# 65 items, not 26: 26 is the slice whose resolution we are trying to escape.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1 sk=$2 sv=$3
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$n" KVH_KEEP=0.18 KVH_STEP_K="$sk" KVH_STEP_V="$sv" \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n step=$sk/$sv"
}
pk s20 2.0 1.9
pk s21 2.1 2.0
cd ..
set +e
SB_SETS="${SB_SETS:-r16}" SB_CANDS="s20=out/s20 s21=out/s21" SB_GPUS="${SB_GPUS:-1}" \
  bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
