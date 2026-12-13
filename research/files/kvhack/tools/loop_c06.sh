#!/bin/bash
# Loop round c06: the step region between h20d (1.3 / 2.0, 67.5x) and h20e (1.6 / 2.5, 84.5x), and keep 0.18, on 156
# RULER items (dev2 + dev3) and LongBench dev. MRCR is left out: c04 showed it cannot rank arms a few points apart.
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
  --out-dir out/$1 KVH_KEEP=$2 KVH_STEP_K=$3 KVH_STEP_V=$4 > out/pack_$1.log 2>&1; }
mkdir -p out
pk h20c 0.2 1.0 1.5; pk h20d 0.2 1.3 2.0; pk h20f 0.2 1.45 2.25; pk h20g 0.2 1.3 2.5; pk h20h 0.2 1.6 2.0; pk h18d 0.18 1.3 2.0
cd ..
set +e
SB_SETS="r16 s16 r8 s8 lb r4 s4" SB_CANDS="h20c=out/h20c h20d=out/h20d h20f=out/h20f h20g=out/h20g h20h=out/h20h h18d=out/h18d" \
  bash kvhack/tools/sbench.sh
