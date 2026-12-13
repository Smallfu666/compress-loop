#!/bin/bash
# Loop round c12: MRCR as the gate. Board 574 (K 2.0 / V 2.0) failed at P 91.5 although local RULER and LongBench were
# above board 525's (K 1.0 / V 1.5, P 97.7); only MRCR had dropped for a V 2.0 arm (#47). Both board files are the
# calibration points here, on MRCR dev + validation (48 items), then RULER + LongBench for the new arms.
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
  --out-dir out/$1 KVH_KEEP=0.2 KVH_STEP_K=$2 KVH_STEP_V=$3 > out/pack_$1.log 2>&1; }
mkdir -p out
pk h20c 1.0 1.5; pk k20v20 2.0 2.0; pk h20h 1.6 2.0; pk k20v15 2.0 1.5; pk k16v15 1.6 1.5; pk k16v175 1.6 1.75
cd ..
set +e
SB_SETS="mrcr mval" SB_CANDS="h20c=out/h20c k20v20=out/k20v20 h20h=out/h20h k20v15=out/k20v15 k16v15=out/k16v15 k16v175=out/k16v175" \
  bash kvhack/tools/sbench.sh
cp out/sbench.json out/sbench_mrcr.json
SB_SETS="r16 s16 r8 s8 lb r4 s4" SB_CANDS="k20v15=out/k20v15 k16v15=out/k16v15 k16v175=out/k16v175" bash kvhack/tools/sbench.sh
