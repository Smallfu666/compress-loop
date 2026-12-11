#!/bin/bash
# Run from an existing, approved GPU allocation. No job submission here.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${KVH_ROOT:-$HERE}"
cd "$ROOT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
exec "${KVH_PYTHON:-$ROOT/venv/bin/python}" harness.py "$@"
