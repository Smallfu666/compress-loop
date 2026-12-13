#!/bin/bash
# Loop round c15: does norm restoration (c10 code, KVH_NORM_K/V) buy back the MRCR loss of a coarse K step?
# #56: K 2.0 at V 1.5 lost 13.8 MRCR-48 points while RULER held-out barely moved (#57). Screen on MRCR dev +
# validation and RULER dev2; the full gate follows only for an arm that helps.
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
pk() { local n=$1 k=$2 v=$3; shift 3
  python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
    --out-dir out/$n KVH_KEEP=0.2 KVH_STEP_K=$k KVH_STEP_V=$v "$@" > out/pack_$n.log 2>&1; }
mkdir -p out
pk k20v15 2.0 1.5
pk k20v15_krow 2.0 1.5 KVH_NORM_K=row
pk k20v15_khead 2.0 1.5 KVH_NORM_K=head
pk k16v15_krow 1.6 1.5 KVH_NORM_K=row
pk k20v20_krow_vhead 2.0 2.0 KVH_NORM_K=row KVH_NORM_V=head
cd ..
set +e
SB_SETS="mrcr mval r16 r8 r4" \
  SB_CANDS="k20v15=out/k20v15 k20v15_krow=out/k20v15_krow k20v15_khead=out/k20v15_khead k16v15_krow=out/k16v15_krow k20v20_krow_vhead=out/k20v20_krow_vhead" \
  bash kvhack/tools/sbench.sh
