#!/bin/bash
# From the repo root, with the fitted KLT and KVzap assets in KVH_STORE.
set -eu
cd kvhack
mkdir -p out
cands=()
pk() {
  local name=c07_$1
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$name" KVH_KEEP=0.2 "KVH_STEP_K=$2" "KVH_STEP_V=$3" \
    "KVH_RND=$4" "KVH_SHRINK=$5" > "out/pack_$name.log" 2>&1
  cands+=("$name=out/$name")
}

pk h20c 1.0 1.5 0.5 0
pk h20e 1.6 2.5 0.5 0
pk h20d 1.3 2.0 0.5 0
pk h20e_rdq 1.6 2.5 0.372 auto
pk h20d_rdq 1.3 2.0 0.372 auto
pk h20d_match 1.1372 1.6696 0.372 auto

cd ..
SB_SETS="r16 s16 r8 s8 lb r4 s4" SB_CANDS="${cands[*]}" bash kvhack/tools/sbench.sh
