#!/bin/bash
# Loop round c13: held-out RULER (per-task slots 100-102, 117 items), never used for tuning. Board 574 (k20v20) lost 6
# points against 525 (h20c) while RULER dev2+dev3 had it 1 point ahead; is that board-item noise or a real loss?
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
  --out-dir out/$1 KVH_KEEP=0.2 KVH_STEP_K=$2 KVH_STEP_V=$3 > out/pack_$1.log 2>&1; }
mkdir -p out
pk h20c 1.0 1.5; pk k20v20 2.0 2.0; pk h20h 1.6 2.0; pk k20v15 2.0 1.5
cd ..
set +e
SB_SETS="t16 t8 t4" SB_CANDS="h20c=out/h20c k20v20=out/k20v20 h20h=out/h20h k20v15=out/k20v15" bash kvhack/tools/sbench.sh
