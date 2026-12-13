#!/bin/bash
# Loop round c01: packs the soft-eviction arms (v11) and the controls from the store, then runs the sharded bench.
# Controls: v10 packed h20c (same fine budget, nothing below the cut) and cand_v8g200t128 (board 423).
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { python tools/pack_v11.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
  --out-dir out/$1 KVH_STEP_K=1.0 KVH_STEP_V=1.5 KVH_FINE=$2 KVH_COARSE=$3 > out/pack_$1.log 2>&1; }
mkdir -p out
pk c01_f20c4 0.20 4; pk c01_f12c4 0.12 4; pk c01_f08c5 0.08 5
python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
  --out-dir out/h20c KVH_KEEP=0.2 KVH_STEP_K=1.0 KVH_STEP_V=1.5 > out/pack_h20c.log 2>&1
cp $KVH_STORE/assets_kvzap.pt out/cand_v8g200t128/assets.pt
cd ..
set +e
SB_CANDS="c01_f20c4=out/c01_f20c4 c01_f12c4=out/c01_f12c4 c01_f08c5=out/c01_f08c5 h20c=out/h20c v8t128=out/cand_v8g200t128" \
  bash kvhack/tools/sbench.sh
