#!/bin/bash
# Loop round c08: how far the K step can go once V stays at 2.0 or 1.75 (c06: V is the sensitive kind, K 1.3 -> 1.6
# cost 0.24 RULER points). Same items as c06 (RULER dev2 + dev3, LongBench dev), h20h as the reference.
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
  --out-dir out/$1 KVH_KEEP=0.2 KVH_STEP_K=$2 KVH_STEP_V=$3 > out/pack_$1.log 2>&1; }
mkdir -p out
pk h20h 1.6 2.0; pk k20v20 2.0 2.0; pk k25v20 2.5 2.0; pk k30v20 3.0 2.0; pk k25v175 2.5 1.75; pk k30v175 3.0 1.75
cd ..
set +e
SB_SETS="r16 s16 r8 s8 lb r4 s4" \
  SB_CANDS="h20h=out/h20h k20v20=out/k20v20 k25v20=out/k25v20 k30v20=out/k30v20 k25v175=out/k25v175 k30v175=out/k30v175" \
  bash kvhack/tools/sbench.sh
