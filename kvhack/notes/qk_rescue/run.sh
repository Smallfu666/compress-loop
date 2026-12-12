#!/bin/bash
# Run in a fresh allocation from the repo root.
set -euo pipefail
export KVH_AGNOSTIC=1 KVH_MASKMODE=normal HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
mkdir -p out
test ! -e out/qk.pt && test ! -e out/paired.jsonl || exit 2
fit=0
python -u kvhack/notes/qk_rescue/fit.py out/fit.tmp >out/fit.log 2>&1 || fit=$?
if (( fit == 0 )); then
    mv out/fit.tmp out/qk.pt
fi
echo "$fit" > out/fit_rc.txt
if [[ ${1:-} == --only-qk && $fit != 0 ]]; then exit "$fit"; fi
python -u kvhack/notes/qk_rescue/screen.py "$@" > out/screen.log 2>&1
exit "$fit"
