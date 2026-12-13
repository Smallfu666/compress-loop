#!/bin/bash
# Bytes check for the per-layer transform codec, one GPU, from the repo root: bash kvhack/tools/probe_klt.sh
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_DATA=$(python -c "from huggingface_hub import snapshot_download as d; print(d('simonjegou/ruler', repo_type='dataset', revision='24adceac8a0e6532936e8d721cd9e9084d2e4686', allow_patterns=['4096/*','8192/*','16384/*']))")
test -f "$KVH_DATA/4096/test-00000-of-00001.parquet" || { echo "KVH_DATA is wrong"; exit 3; }
export KVH_O=$PWD/out
STORE=${KVH_STORE:-${XDG_CACHE_HOME:?}/kvh-lowrank}
mkdir -p "$KVH_O" "$STORE"
cd kvhack
HF_HUB_OFFLINE=0 python tools/make_bench2.py > $KVH_O/make_bench2.log 2>&1 || { tail -5 $KVH_O/make_bench2.log; exit 4; }
HF_HUB_OFFLINE=0 python tools/make_mrcr.py > $KVH_O/make_mrcr.log 2>&1 || { tail -5 $KVH_O/make_mrcr.log; exit 4; }
HF_HUB_OFFLINE=0 python tools/make_kvzap_assets.py $STORE/assets_kvzap.pt > $KVH_O/make_kvzap.log 2>&1 || { tail -5 $KVH_O/make_kvzap.log; exit 4; }
HF_HUB_OFFLINE=0 python tools/klt_probe.py --assets $STORE/assets_kvzap.pt --store $STORE/${PROBE_STORE:-klt_v1.pt} --out $KVH_O/probe.json \
  --segments ${PROBE_SEGMENTS:-60} --per-set ${PROBE_PER_SET:-8} --layer-step ${PROBE_LAYER_STEP:-4} > $KVH_O/probe.log 2>&1 || { tail -20 $KVH_O/probe.log; exit 6; }
grep -v Fetching $KVH_O/probe.log | grep -v "^probed" | tail -60
