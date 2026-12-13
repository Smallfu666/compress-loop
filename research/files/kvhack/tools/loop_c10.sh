#!/bin/bash
# Compare norm restoration at two step pairs on the same dev items as c08.
set -eu
cd kvhack
mkdir -p out
cands=()
pk() {
  local name=$1
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$name" KVH_KEEP=0.2 "KVH_STEP_K=$2" "KVH_STEP_V=$3" \
    "KVH_NORM_K=$4" "KVH_NORM_V=$5" > "out/pack_$name.log" 2>&1
  cands+=("$name=out/$name")
}
pk h20e         1.6 2.5 0    0
pk h20e_khead   1.6 2.5 head 0
pk h20e_krow    1.6 2.5 row  0
pk h20e_kvhead  1.6 2.5 head head
pk k25v20       2.5 2.0 0    0
pk k25v20_krow  2.5 2.0 row  0
cd ..
SB_SETS="r16 s16 r8 s8 lb r4 s4" SB_CANDS="${cands[*]}" bash kvhack/tools/sbench.sh
