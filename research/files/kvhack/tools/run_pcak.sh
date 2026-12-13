#!/bin/bash
# #163: KVTC-style key-heavy all-position PCA at ~983 B/token (150x): K rank 1024, V rank 512 per block, rANS.
cd ~/ivan_kvhack/sink/kvhack && . ../../compress-loop/.venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REV=b968826d9c46dd6066d109eabc6255188de91218 W=~/ivan_kvhack/sink/.runs/pca H=~/ivan_kvhack/sink/.runs/pcak O=~/ivan_kvhack/sink/.runs/p50
mkdir -p $H
python tools/pca_fit.py an --assets $W/assets.pt --maxtok 8192 --rk 1024 --rv 512 --targets 983 --out $H/an.json > $H/an.log 2>&1
echo "AN rc=$? $(date +%H:%M:%S)"; grep -E "TARGET|split" $H/an.log
F=$(python -c "import json;print(round(json.load(open('$H/an.json'))['targets']['983']['f'],4))")
RK=$(python -c "import json;print(json.load(open('$H/an.json'))['rk'])"); RV=$(python -c "import json;print(json.load(open('$H/an.json'))['rv'])")
echo "RK=$RK RV=$RV F=$F"
run() { n=$1; shift
  env KVH_PCA_ASSETS=$W/assets.pt KVH_PCA_RK=$RK KVH_PCA_RV=$RV KVH_PCA_F=$F python tools/bench2.py --solution solutions/pca.py \
    --data data/sub4090/panel50.jsonl --revision $REV --out $O/$n.jsonl "$@" > $O/$n.log 2>&1
  echo "RUN $n rc=$? rows=$(grep -c . $O/$n.jsonl 2>/dev/null) $(date +%H:%M:%S)"; }
run pcaksmoke --limit 2; tail -2 $O/pcaksmoke.log | cut -c1-200
run pcak983
cd ~/ivan_kvhack/sink && python3 an50.py pca2048 pcak983 | tail -2
echo ALL_DONE
