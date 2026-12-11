#!/bin/bash
# Loop round c09: does the c05 gain come from the last layer alone? Paired on RULER dev2 + dev3 (156) and LongBench dev.
# Needs KVH_STORE with klt_v1.pt, assets_kvzap.pt and sens_c05.pt (the c05 probe output, mult [36, 2]).
set -e
cd kvhack
mkdir -p out
python - <<'PY'
import os, torch
s = torch.load(os.path.join(os.environ["KVH_STORE"], "sens_c05.pt"), weights_only=True)
m = torch.ones_like(s["mult"])
m[-1] = s["mult"][-1]  # only the last layer's K and V multipliers, every other layer at 1
torch.save(dict(mult=m), "out/sens_last.pt")
print("c05 mult last layer", s["mult"][-1].tolist())
PY
pk() { local n=$1 k=$2 v=$3; shift 3
  python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
    --out-dir out/$n "$@" KVH_KEEP=0.2 KVH_STEP_K=$k KVH_STEP_V=$v > out/pack_$n.log 2>&1; }
pk h20d 1.3 2.0; pk h20d_sens 1.3 2.0 --sens $KVH_STORE/sens_c05.pt
pk h20h 1.6 2.0; pk h20h_sens 1.6 2.0 --sens $KVH_STORE/sens_c05.pt; pk h20h_last 1.6 2.0 --sens out/sens_last.pt
cd ..
set +e
SB_SETS="r16 s16 r8 s8 lb r4 s4" \
  SB_CANDS="h20d=out/h20d h20d_sens=out/h20d_sens h20h=out/h20h h20h_sens=out/h20h_sens h20h_last=out/h20h_last" \
  bash kvhack/tools/sbench.sh
