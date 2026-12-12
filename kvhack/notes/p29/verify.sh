#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
work="/work/$USER"
for exe in "$work"/kvh/venv/bin/python "$work"/venvs/{kvh,kvhack}/bin/python python; do
    if "$exe" -c 'import torch, transformers; assert transformers.__version__=="4.57.6" and torch.cuda.is_available()' 2>/dev/null; then
        exec "$exe" -u kvhack/notes/p29/verify.py
    fi
done
echo "No compatible cached environment"
exit 6
