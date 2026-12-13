#!/bin/bash
# Loop round c34: LongBench on all 156 local items (dev 39, validation 39, test 78) for the keep / K row restoration
# arms, so the board mix (RULER-heavy plus LongBench, MRCR small per the fits in #83) can be checked against boards
# 663 (keep 0.20, 97.82) and 687 (keep 0.18, 92.55) and used to choose the next keep.
# C34_ARMS lists "name:keep[:row]" entries. From the repo root inside an allocation.
set -e
cd kvhack
mkdir -p out
cands=""
for a in ${C34_ARMS:?set C34_ARMS}; do
  IFS=: read -r n k row <<< "$a"
  python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
    --out-dir out/$n KVH_KEEP=$k KVH_STEP_K=1.6 KVH_STEP_V=1.5 ${row:+KVH_NORM_K=row} > out/pack_$n.log 2>&1
  cands+=" $n=out/$n"
done
cd ..
set +e
SB_SETS="lb lbv lbt" SB_CANDS="$cands" bash kvhack/tools/sbench.sh
