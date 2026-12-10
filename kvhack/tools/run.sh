#!/bin/bash
# Usage: tools/run.sh <harness args...>   (runs inside the held allocation)
cd /work/$USER/kvh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=/work/$USER/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec venv/bin/python harness.py "$@"
