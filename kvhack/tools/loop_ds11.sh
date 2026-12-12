#!/bin/bash
# ds r17: timing alone. The judge allows 60 s per item from prefill to decode (board.md 12-11 13:50).
# Our MRCR max_t read 70.5 s with three arms sharing one GPU; a candidate that times out scores nothing,
# so this runs the candidate alone and reports the real per-item time.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
  --unit head --fit all --out-dir out/a18 KVH_KEEP=0.18 KVH_STEP_K=2.0 KVH_STEP_V=1.9 \
  > out/pack_a18.log 2>&1 || { tail -5 out/pack_a18.log; exit 8; }
echo "packed a18"
cd ..
set +e
SB_SETS="${SB_SETS:-mrcr}" SB_CANDS="a18=out/a18" SB_GPUS=1 SB_TIMEOUT=2400 \
  bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
