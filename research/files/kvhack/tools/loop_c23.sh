#!/bin/bash
# From the repo root in an existing single H100/H200 allocation with a warm cache.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 KVH_TAIL=128
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${KVH_STORE:?set KVH_STORE to the fitted asset directory}"
mkdir -p out
timeout -k 5s 29m "${KVH_PYTHON:-python}" -u kvhack/tools/dpcm_probe.py \
  --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
  --out out/dpcm_probe.json 2>&1 | tee out/dpcm_probe.txt
