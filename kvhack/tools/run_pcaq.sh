#!/bin/bash
# #162: wider 2-bit Lloyd-Max all-position PCA (K 512 / V 1024 per block, ~768 B/token), panel50.
cd ~/ivan_kvhack/sink/kvhack && . ../../compress-loop/.venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REV=b968826d9c46dd6066d109eabc6255188de91218 W=~/ivan_kvhack/sink/.runs/pca O=~/ivan_kvhack/sink/.runs/p50
run() { n=$1; shift
  env KVH_PCA_ASSETS=$W/assets.pt KVH_PCA_RK=512 KVH_PCA_RV=1024 python tools/bench2.py --solution solutions/pcaq.py \
    --data data/sub4090/panel50.jsonl --revision $REV --out $O/$n.jsonl "$@" > $O/$n.log 2>&1
  echo "RUN $n rc=$? rows=$(grep -c . $O/$n.jsonl 2>/dev/null) $(date +%H:%M:%S)"; }
run pcaqsmoke --limit 2; tail -2 $O/pcaqsmoke.log | cut -c1-200
run pcaq
cd ~/ivan_kvhack/sink && python3 an50.py pca2048 pcaq | tail -2
echo ALL_DONE
