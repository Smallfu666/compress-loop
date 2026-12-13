#!/bin/bash
# #155: training-free cross-layer block PCA codec (keeps every token). fit -> held-out analysis -> smoke -> panel50 arms.
cd ~/ivan_kvhack/sink/kvhack && . ../../compress-loop/.venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REV=b968826d9c46dd6066d109eabc6255188de91218 W=~/ivan_kvhack/sink/.runs/pca O=~/ivan_kvhack/sink/.runs/p50
mkdir -p $W $O
echo "START $(date +%H:%M:%S)"
[ -f $W/assets.pt ] || python tools/pca_fit.py fit --assets $W/assets.pt --maxtok 8192 --rmax 1024 > $W/fit.log 2>&1
echo "FIT rc=$? $(date +%H:%M:%S)"; grep -E "eigh|done|saved" $W/fit.log
python tools/pca_fit.py an --assets $W/assets.pt --maxtok 8192 --rtot 1280 --out $W/an.json > $W/an.log 2>&1
echo "AN rc=$? $(date +%H:%M:%S)"; grep -E "split|trunc|TARGET|token-id" $W/an.log
RK=$(python -c "import json;print(json.load(open('$W/an.json'))['rk'])")
RV=$(python -c "import json;print(json.load(open('$W/an.json'))['rv'])")
F() { python -c "import json;print(round(json.load(open('$W/an.json'))['targets']['$1']['f'],4))"; }
F2048=$(F 2048); F1024=$(F 1024)
echo "RK=$RK RV=$RV F2048=$F2048 F1024=$F1024"
run() { n=$1; f=$2; shift 2
  env KVH_PCA_ASSETS=$W/assets.pt KVH_PCA_RK=$RK KVH_PCA_RV=$RV KVH_PCA_F=$f KVH_PCA_LOG=$W/$n.diag.jsonl \
    python tools/bench2.py --solution solutions/pca.py --data data/sub4090/panel50.jsonl --revision $REV --out $O/$n.jsonl "$@" > $O/$n.log 2>&1
  echo "RUN $n f=$f rc=$? rows=$(grep -c . $O/$n.jsonl 2>/dev/null) $(date +%H:%M:%S)"; }
run pcasmoke $F2048 --limit 2; tail -4 $O/pcasmoke.log | cut -c1-300
run pca2048 $F2048
run pca1024 $F1024
echo ALL_DONE
