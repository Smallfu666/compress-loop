#!/bin/bash
# Loop round c14: candidates that keep MRCR. #56 showed MRCR-48 separates board 525 (h20c, 95.1) from 574 (k20v20,
# 83.8), and that K 2.0 hurts MRCR even at V 1.5 (81.3); K 1.6 / V 1.5 kept MRCR dev at 97.7 (62x).
# Every arm on RULER dev2 + dev3, MRCR dev + validation; then k16v15 on the held-out RULER slice (pairs with #57).
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { local n=$1 k=$2 v=$3; shift 3
  python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
    --out-dir out/$n KVH_KEEP=0.2 KVH_STEP_K=$k KVH_STEP_V=$v "$@" > out/pack_$n.log 2>&1; }
mkdir -p out
pk h20c 1.0 1.5; pk k16v15 1.6 1.5; pk k13v15 1.3 1.5
pk k16v15_tail1 1.6 1.5 KVH_TAILSTEP=1.0
pk k16v15_tiers 1.6 1.5 KVH_TIERS=0.25:0.7:1.1262478804
cd ..
set +e
SB_SETS="mrcr mval r16 s16 r8 s8 r4 s4" \
  SB_CANDS="h20c=out/h20c k16v15=out/k16v15 k13v15=out/k13v15 k16v15_tail1=out/k16v15_tail1 k16v15_tiers=out/k16v15_tiers" \
  bash kvhack/tools/sbench.sh
cp out/sbench.json out/sbench_main.json
SB_SETS="t16 t8 t4" SB_CANDS="k16v15=out/k16v15" bash kvhack/tools/sbench.sh
