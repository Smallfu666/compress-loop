#!/bin/bash
# Loop round c03: span pooling of the KVzap scores (KVH_POOL) under a smaller fine share, with and without the
# coarse tier, through v12 with prediction off. Drop-only references at keep .15/.12 are in #44.
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { python tools/pack_v12.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
  --out-dir out/$1 KVH_FINE=$2 KVH_COARSE=$3 KVH_POOL=$4 KVH_PRED=0 > out/pack_$1.log 2>&1; }
mkdir -p out
pk c03_f15p31hard 0.15 0 31; pk c03_f15p31c4 0.15 4 31; pk c03_f12p31c4 0.12 4 31
cd ..
set +e
SB_CANDS="c03_f15p31hard=out/c03_f15p31hard c03_f15p31c4=out/c03_f15p31c4 c03_f12p31c4=out/c03_f12p31c4" \
  bash kvhack/tools/sbench.sh
