#!/bin/bash
# r1a GPU probe, one interactive allocation: a 512-token smoke guard, then 4k (all queries), then 16k (stride 16).
set -x
cd "$(dirname "$0")/.." || exit 3   # kvhack/
mkdir -p out
python -V; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
T0=$(date +%s)
python notes/r1a_probe.py --seq 512   --stride 1  --out out/smoke.pt            || exit 4
echo "SMOKE OK $(( $(date +%s) - T0 ))s"
python notes/r1a_probe.py --seq 4096  --stride 1  --out out/attn_kvzap_4k.pt   || exit 5
echo "4K OK $(( $(date +%s) - T0 ))s"
python notes/r1a_probe.py --seq 16384 --stride 16 --out out/attn_kvzap_16k.pt  || exit 6
echo "16K OK $(( $(date +%s) - T0 ))s"
ls -la out/attn_kvzap_*.pt out/attn_kvzap_*.json out/smoke*
