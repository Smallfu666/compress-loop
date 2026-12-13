#!/bin/bash
# Loop round c19: fewer kept slots on the gated K 1.6 / V 1.5 codec (#64, #65), plain and with K row restoration.
# C19_KEEP picks the keep share (0.18 or 0.16); full gate: RULER dev2, dev3, held-out and MRCR dev, validation, test.
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
K=${C19_KEEP:?set C19_KEEP}; T=${K#0.}
pk() { local n=$1; shift
  python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
    --out-dir out/$n KVH_KEEP=$K KVH_STEP_K=1.6 KVH_STEP_V=1.5 "$@" > out/pack_$n.log 2>&1; }
mkdir -p out
pk k16v15_p$T; pk k16v15_krow_p$T KVH_NORM_K=row
cd ..
set +e
SB_SETS="mrcr mval mtest r16 s16 t16 r8 s8 t8 r4 s4 t4" \
  SB_CANDS="k16v15_p$T=out/k16v15_p$T k16v15_krow_p$T=out/k16v15_krow_p$T" bash kvhack/tools/sbench.sh
