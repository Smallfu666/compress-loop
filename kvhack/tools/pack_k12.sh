#!/bin/bash
# Pack the keep-.12 candidate and nothing else, so the artifact lands in out/ and comes back with the job.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
  --unit head --fit all --out-dir out/k12 KVH_KEEP=0.12 KVH_STEP_K=1.6 KVH_STEP_V=1.5 \
  > out/pack_k12.log 2>&1 || { tail -5 out/pack_k12.log; exit 8; }
cd ..
sha256sum kvhack/out/k12/compress.py kvhack/out/k12/assets.pt | tee out/SHA256SUMS
ls -l kvhack/out/k12/
