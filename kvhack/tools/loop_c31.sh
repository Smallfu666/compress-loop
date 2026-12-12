#!/bin/bash
# Loop round c31: the board pools RULER, LongBench and MRCR into one P, so judge K row restoration by the fused P.
# Adds the missing LongBench rows for the keep 0.18 arms of c19 (#67) and runs K row restoration at keep 0.20 on
# every slice, so fused P can be calibrated against boards 663 (keep 0.20, 97.82) and 687 (keep 0.18, 92.55).
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { local n=$1 k=$2; shift 2
  python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
    --out-dir out/$n KVH_KEEP=$k KVH_STEP_K=1.6 KVH_STEP_V=1.5 "$@" > out/pack_$n.log 2>&1; }
mkdir -p out
pk k16v15_p18 0.18; pk k16v15_krow_p18 0.18 KVH_NORM_K=row; pk k16v15_krow 0.2 KVH_NORM_K=row
cd ..
set +e
SB_SETS="lb mrcr mval mtest r16 s16 t16 r8 s8 t8 r4 s4 t4" SB_CANDS="k16v15_krow=out/k16v15_krow" \
  bash kvhack/tools/sbench.sh
SB_SETS="lb" SB_CANDS="k16v15_p18=out/k16v15_p18 k16v15_krow_p18=out/k16v15_krow_p18" bash kvhack/tools/sbench.sh
