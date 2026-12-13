#!/bin/bash
# #157 optional 180x point: same codec, f from the held-out analysis for 819 B/token.
cd ~/ivan_kvhack/sink/kvhack && . ../../compress-loop/.venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
W=~/ivan_kvhack/sink/.runs/pca O=~/ivan_kvhack/sink/.runs/p50
env KVH_PCA_ASSETS=$W/assets.pt KVH_PCA_RK=470 KVH_PCA_RV=810 KVH_PCA_F=2.1481 KVH_PCA_LOG=$W/pca819.diag.jsonl \
  python tools/bench2.py --solution solutions/pca.py --data data/sub4090/panel50.jsonl --revision b968826d9c46dd6066d109eabc6255188de91218 --out $O/pca819.jsonl > $O/pca819.log 2>&1
echo "RUN pca819 rc=$? rows=$(grep -c . $O/pca819.jsonl) $(date +%H:%M:%S)"; echo ALL_DONE
