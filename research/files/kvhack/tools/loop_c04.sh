#!/bin/bash
# Loop round c04: where board 525 loses P, and how much ratio coarser steps buy.
# - sel: cand_v8g200t128 with every kept slot at 8 bits (KVzap keep 0.20, rounding nearly lossless): selection loss.
# - h20d / h20e: v10 h20c (board 525, steps 1.0 / 1.5) with steps 1.3 / 2.0 and 1.6 / 2.5.
# - h20c: board 525's own setting, as the reference on these items.
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
  --out-dir out/$1 KVH_KEEP=0.2 KVH_STEP_K=$2 KVH_STEP_V=$3 > out/pack_$1.log 2>&1; }
mkdir -p out
pk h20c 1.0 1.5; pk h20d 1.3 2.0; pk h20e 1.6 2.5
cp $KVH_STORE/assets_kvzap.pt out/cand_v8g200sel/assets.pt
cd ..
set +e
SB_CANDS="sel=out/cand_v8g200sel h20c=out/h20c h20d=out/h20d h20e=out/h20e" bash kvhack/tools/sbench.sh
