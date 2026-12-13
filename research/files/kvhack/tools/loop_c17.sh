#!/bin/bash
# Loop round c17: K row-norm restoration passed the MRCR-48 gate at K 1.6 / V 1.5 (96.3 vs h20c 95.1, #60).
# (1) the rest of the gate for k16v15_krow: RULER dev3 and held-out, MRCR test; (2) K 1.8 with row restoration, and
# V row restoration on top, on the full gate.
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { local n=$1 k=$2 v=$3; shift 3
  python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
    --out-dir out/$n KVH_KEEP=0.2 KVH_STEP_K=$k KVH_STEP_V=$v "$@" > out/pack_$n.log 2>&1; }
mkdir -p out
pk k16v15_krow 1.6 1.5 KVH_NORM_K=row
pk k18v15_krow 1.8 1.5 KVH_NORM_K=row
pk k18v15_kvrow 1.8 1.5 KVH_NORM_K=row KVH_NORM_V=row
cd ..
set +e
SB_SETS="mtest s16 t16 s8 t8 s4 t4" SB_CANDS="k16v15_krow=out/k16v15_krow" bash kvhack/tools/sbench.sh
cp out/sbench.json out/sbench_k16.json
SB_SETS="mrcr mval mtest r16 s16 t16 r8 s8 t8 r4 s4 t4" \
  SB_CANDS="k18v15_krow=out/k18v15_krow k18v15_kvrow=out/k18v15_kvrow" bash kvhack/tools/sbench.sh
