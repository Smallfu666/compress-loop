#!/bin/bash
# coder agent (#154): disjoint panel30b: #150 replay probe (gm045, gm078, k20), then gm045 and gm078 generation runs (plain coder).
cd ~/ivan_kvhack/sink && . ../compress-loop/.venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=~/ivan_kvhack/sink/.runs/p30b REV=b968826d9c46dd6066d109eabc6255188de91218 A=~/ivan_kvhack/sink/.runs/s1/pk/assets.pt
mkdir -p $O
python probe.py data/sub4090/panel30b.jsonl $O/probe.jsonl gm045,gm078,k20 > $O/probe.log 2>&1
echo "RUN probe rc=$? rows=$(grep -c . $O/probe.jsonl) $(date +%H:%M:%S)"
cd kvhack
for arm in gm045:0.045 gm078:0.078; do n=${arm%%:*}; k=${arm##*:}
  env KVH_ASSETS=$A KVH_KEEP=$k KVH_TAIL=16 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_TAILSTEP=0.5 KVH_PRED=0 KVH_PACK2=0 KVH_SCORE=kvzip+gm \
    python tools/bench2.py --solution solutions/v10.py --data data/sub4090/panel30b.jsonl --revision $REV --out $O/$n.jsonl > $O/$n.log 2>&1
  echo "RUN $n rc=$? rows=$(grep -c . $O/$n.jsonl) $(date +%H:%M:%S)"
done
echo ALL_DONE
