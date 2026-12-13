#!/bin/bash
# Loop round c22: union selection (KVH_SCORE=union) on the gated K 1.6 / V 1.5 codec. #71 found KVzip selection
# better on RULER and KVzap better on MRCR; the union keeps a slot when either ranks it high. C22_KEEP picks the
# keep share; full gate: RULER dev2, dev3, held-out and MRCR dev, validation, test.
# From the repo root inside an allocation, with KVH_STORE filled by tools/probe_klt.sh.
set -e
cd kvhack
K=${C22_KEEP:?set C22_KEEP}; n=union_p${K#0.}
mkdir -p out
python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
  --out-dir out/$n KVH_SCORE=union KVH_KEEP=$K KVH_STEP_K=1.6 KVH_STEP_V=1.5 > out/pack_$n.log 2>&1
cd ..
set +e
SB_SETS="mrcr mval mtest r16 s16 t16 r8 s8 t8 r4 s4 t4" SB_CANDS="$n=out/$n" bash kvhack/tools/sbench.sh
