#!/bin/bash
# Loop round c02: packs the cross-token prediction arms (v12) and runs the sharded bench. Controls are in round c01
# (job 1014648: v10 h20c, c01_f20c4, cand_v8g200t128) on the same items and cached identity runs.
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { python tools/pack_v12.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
  --out-dir out/$1 KVH_FINE=$2 KVH_COARSE=$3 KVH_PRED=1 KVH_MATCHES=2 KVH_WINDOW=128 > out/pack_$1.log 2>&1; }
mkdir -p out
pk c02_f20c4 0.20 4; pk c02_f20hard 0.20 0; pk c02_f15hard 0.15 0
cd ..
set +e
SB_CANDS="c02_f20c4=out/c02_f20c4 c02_f20hard=out/c02_f20hard c02_f15hard=out/c02_f15hard" bash kvhack/tools/sbench.sh
