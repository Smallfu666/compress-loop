#!/bin/bash
# Loop round c32: quality of K row restoration at keep 0.14 and 0.12 on every slice the board may pool (RULER dev2,
# dev3, held-out; MRCR 84; LongBench), plus the missing LongBench rows at keep 0.16. Quality does not depend on the
# lossless coder (decoded cache is identical), so plain-coded arms are enough here.
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { local n=$1 k=$2; shift 2
  python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
    --out-dir out/$n KVH_KEEP=$k KVH_STEP_K=1.6 KVH_STEP_V=1.5 "$@" > out/pack_$n.log 2>&1; }
mkdir -p out
pk k16v15_krow_p14 0.14 KVH_NORM_K=row; pk k16v15_krow_p12 0.12 KVH_NORM_K=row
pk k16v15_krow_p16 0.16 KVH_NORM_K=row; pk k16v15_p16 0.16
cd ..
set +e
SB_SETS="lb mrcr mval mtest r16 s16 t16 r8 s8 t8 r4 s4 t4" \
  SB_CANDS="k16v15_krow_p14=out/k16v15_krow_p14 k16v15_krow_p12=out/k16v15_krow_p12" bash kvhack/tools/sbench.sh
SB_SETS="lb" SB_CANDS="k16v15_krow_p16=out/k16v15_krow_p16 k16v15_p16=out/k16v15_p16" bash kvhack/tools/sbench.sh
