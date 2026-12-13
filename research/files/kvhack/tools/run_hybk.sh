#!/bin/bash
# #170: key-heavy PCA base (rk 1024 / rv 512, every position) under exact GM rows, about 983 B/token total. Plain coder.
cd ~/ivan_kvhack/sink/kvhack && . ../../compress-loop/.venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REV=b968826d9c46dd6066d109eabc6255188de91218 W=~/ivan_kvhack/sink/.runs/pca H=~/ivan_kvhack/sink/.runs/hybk O=~/ivan_kvhack/sink/.runs/p50
mkdir -p $H
python tools/pca_fit.py an --assets $W/assets.pt --maxtok 8192 --rk 1024 --rv 512 --targets 480,650 --out $H/an.json > $H/an.log 2>&1
grep TARGET $H/an.log
J() { python -c "import json;a=json.load(open('$H/an.json'));print($1)"; }
F480=$(J "round(a['targets']['480']['f'],4)"); F650=$(J "round(a['targets']['650']['f'],4)"); echo "F480=$F480 F650=$F650"
G="KVH_ASSETS=$HOME/ivan_kvhack/sink/.runs/s1/pk/assets.pt KVH_TAIL=16 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_TAILSTEP=0.5 KVH_PRED=0 KVH_PACK2=0 KVH_SCORE=kvzip+gm"
run() { n=$1; k=$2; f=$3; shift 3
  env $G KVH_PCA_ASSETS=$W/assets.pt KVH_PCA_RK=1024 KVH_PCA_RV=512 KVH_PCA_F=$f KVH_KEEP=$k KVH_HYB_LOG=$H/$n.bytes.jsonl \
    python tools/bench2.py --solution solutions/hybrid.py --data data/sub4090/panel50.jsonl --revision $REV --out $O/$n.jsonl "$@" > $O/$n.log 2>&1
  echo "RUN $n keep=$k f=$f rc=$? rows=$(grep -c . $O/$n.jsonl 2>/dev/null) $(date +%H:%M:%S)"; }
rm -f $H/*.bytes.jsonl
run hk05 0.05 $F480
run hk03 0.03 $F650
cd ~/ivan_kvhack/sink && python3 an50b.py gm078 pcak983 hk05 hk03
echo ALL_DONE
