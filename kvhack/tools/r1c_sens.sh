# ds-r1c: per-layer sensitivity for the keep-allocation axis. 10 GPU-minute budget.
#   python tools/sens.py --corpus file --text notes/r1c_text.txt --segments 2 --cont 128 --max-len 4096 \
#                        --eps 0.02 --out out/sens_r1c.pt --dump out/sens_r1c.json
# then the allocator turns sens into a 36-dim keep vector under the measured per-layer price.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY="${KVH_PYTHON:-python}"
mkdir -p out
date +%s > out/r1c_start
"$PY" tools/sens.py --corpus file --text notes/r1c_text.txt --segments 2 --cont 128 --max-len 4096 \
    --eps 0.02,0.08 --out out/sens_r1c.pt --dump out/sens_r1c.json 2>&1 | tee out/sens_r1c.log
"$PY" notes/r1c_alloc.py --sens out/sens_r1c.pt --layers notes/r1c_layers.json \
    --target-keep 0.10 --out out/r1c_keep.json 2>&1 | tee -a out/sens_r1c.log
echo "elapsed_seconds $(( $(date +%s) - $(cat out/r1c_start) ))"
