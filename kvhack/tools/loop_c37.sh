#!/bin/bash
# Loop round c37: free K norm restoration from Qwen3's per-layer key RMSNorm (KVH_QK, decoder only, zero bits).
# Fits u = 1 / w^2 on public WikiText, then benches C37_ARMS ("name:keep:qk[:step_k[:step_v]]") on C37_SETS against identity.
# From the repo root inside an allocation.
set -e
cd kvhack
mkdir -p out
HF_HUB_OFFLINE=1 python tools/fit_qk.py --out out/qk.pt > out/fit_qk.log 2>&1 || { tail -5 out/fit_qk.log; exit 3; }
tail -1 out/fit_qk.log
cands=""
for a in ${C37_ARMS:?set C37_ARMS}; do
  IFS=: read -r n k qk sk sv <<< "$a"
  python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
    --qk out/qk.pt --out-dir out/$n KVH_KEEP=$k KVH_STEP_K=${sk:-1.6} KVH_STEP_V=${sv:-1.5} KVH_QK=$qk > out/pack_$n.log 2>&1
  cands+=" $n=out/$n"
done
cd ..
set +e
SB_SETS="${C37_SETS:-lb lbv lbt mrcr r16 s16 t16 r8}" SB_CANDS="$cands" bash kvhack/tools/sbench.sh
