#!/bin/bash
# Loop round c16: (1) MRCR test (36 items, never used) for h20c and k16v15, the 07:45 candidate that missed the MRCR-48
# gate by 0.8 (#59); (2) a 256-token tail (KVH_TAIL), since a coarser tail cost 10 MRCR points (#59), on coarser bodies.
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { local n=$1 k=$2 v=$3; shift 3
  python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
    --out-dir out/$n KVH_KEEP=0.2 KVH_STEP_K=$k KVH_STEP_V=$v "$@" > out/pack_$n.log 2>&1; }
mkdir -p out
pk h20c 1.0 1.5; pk k16v15 1.6 1.5
pk k16v15_t256 1.6 1.5 KVH_TAIL=256; pk k20v15_t256 2.0 1.5 KVH_TAIL=256; pk k16v20_t256 1.6 2.0 KVH_TAIL=256
cd ..
set +e
SB_SETS="mtest mrcr mval r16 s16 r8 s8 r4 s4" \
  SB_CANDS="k16v15_t256=out/k16v15_t256 k20v15_t256=out/k20v15_t256 k16v20_t256=out/k16v20_t256" bash kvhack/tools/sbench.sh
cp out/sbench.json out/sbench_tail.json
SB_SETS="mtest" SB_CANDS="h20c=out/h20c k16v15=out/k16v15" bash kvhack/tools/sbench.sh
