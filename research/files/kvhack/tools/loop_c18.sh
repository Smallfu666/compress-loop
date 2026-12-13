#!/bin/bash
# Loop round c18: (1) MRCR test (36 items, never used) for h20c and the row-restored candidates (#62's mtest shard
# failed on a missing --split test); (2) a screen of V 1.7 with K row restoration, with and without V restoration.
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { local n=$1 k=$2 v=$3; shift 3
  python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
    --out-dir out/$n KVH_KEEP=0.2 KVH_STEP_K=$k KVH_STEP_V=$v "$@" > out/pack_$n.log 2>&1; }
mkdir -p out
pk h20c 1.0 1.5; pk k16v15 1.6 1.5
pk k16v15_krow 1.6 1.5 KVH_NORM_K=row; pk k18v15_krow 1.8 1.5 KVH_NORM_K=row
pk k18v15_kvrow 1.8 1.5 KVH_NORM_K=row KVH_NORM_V=row
pk k16v17_krow 1.6 1.7 KVH_NORM_K=row; pk k16v17_kvrow 1.6 1.7 KVH_NORM_K=row KVH_NORM_V=row
cd ..
set +e
SB_SETS="mtest" SB_CANDS="h20c=out/h20c k16v15=out/k16v15 k16v15_krow=out/k16v15_krow k18v15_krow=out/k18v15_krow k18v15_kvrow=out/k18v15_kvrow" \
  bash kvhack/tools/sbench.sh
cp out/sbench.json out/sbench_mtest.json
SB_SETS="mrcr mval r16 r8 r4" SB_CANDS="k16v17_krow=out/k16v17_krow k16v17_kvrow=out/k16v17_kvrow" bash kvhack/tools/sbench.sh
