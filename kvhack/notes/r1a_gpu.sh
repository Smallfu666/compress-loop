#!/bin/bash
# r1a GPU probe: KVzap score vs attention mass per (layer, kv_head, token), on generic text, one job.
# 4k first (cheap, guarantees a deliverable), then 16k with a strided query subset.
set -x
export HF_HUB_OFFLINE=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
mkdir -p out
cd "$(dirname "$0")/.." || exit 3   # kvhack/
python notes/r1a_probe.py --seq 4096  --stride 1 --out out/attn_kvzap_4k.pt  || exit 4
python notes/r1a_probe.py --seq 16384 --stride 16 --out out/attn_kvzap_16k.pt || exit 5
ls -la out/attn_kvzap_*.pt out/attn_kvzap_*.json
