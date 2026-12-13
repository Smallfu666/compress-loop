#!/usr/bin/env bash
# Pick the existing offline model, public dataset and contest venv. No downloads.
set -euo pipefail
export KVH_AGNOSTIC=1 KVH_MASKMODE=normal HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
work="/work/$USER"
rev=b968826d9c46dd6066d109eabc6255188de91218
for home in "$HF_HOME" "$work"/kvh/{hf,hf_home,cache,.cache/huggingface} "$work"/{hf,huggingface,hf_home}; do
    if [ -f "$home/hub/models--Qwen--Qwen3-8B/snapshots/$rev/config.json" ]; then
        export HF_HOME="$home" HF_HUB_CACHE="$home/hub"
        break
    fi
done
if [ ! -f "$HF_HOME/hub/models--Qwen--Qwen3-8B/snapshots/$rev/config.json" ]; then
    echo "No cached model revision"
    exit 4
fi
for dir in "$HF_HOME"/hub/datasets--simonjegou--ruler/snapshots/24adceac* "$work"/kvh/{data,ruler,ruler-data} "$work"/.cache/huggingface/hub/datasets--simonjegou--ruler/snapshots/24adceac*; do
    if [ -f "$dir/4096/test-00000-of-00001.parquet" ]; then
        export KVH_DATA="$dir"
        break
    fi
done
test -n "${KVH_DATA:-}" || { echo "No cached RULER data"; exit 5; }
for exe in "$work"/kvh/venv/bin/python "$work"/venvs/{kvh,kvhack}/bin/python python; do
    if "$exe" -c 'import torch, transformers, pyarrow; assert transformers.__version__=="4.57.6" and torch.cuda.is_available()' 2>/dev/null; then
        cd kvhack
        "$exe" -u notes/p42/check.py
        exec "$exe" -u notes/p42/screen.py "${1:-pilot}"
    fi
done
echo "No compatible cached environment"
exit 6
