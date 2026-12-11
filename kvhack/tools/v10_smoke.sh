#!/bin/bash
# First run of v10 on a GPU: the coder on CUDA, time per item, bytes by part and the error each step makes.
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_DATA=$(python -c "from huggingface_hub import snapshot_download as d; print(d('simonjegou/ruler', repo_type='dataset', revision='24adceac8a0e6532936e8d721cd9e9084d2e4686', allow_patterns=['4096/*','8192/*','16384/*']))")
test -f "$KVH_DATA/4096/test-00000-of-00001.parquet" || { echo "KVH_DATA is wrong"; exit 3; }
export KVH_O=$PWD/out KVH_AGNOSTIC=1
STORE=${XDG_CACHE_HOME:?}/kvh-lowrank
export KVH_KLT=$STORE/klt_v1.pt KVH_ASSETS=$STORE/assets_kvzap.pt KVH_UNIT=layer
test -f $KVH_KLT -a -f $KVH_ASSETS || { echo "bases or KVzap weights missing in the store"; exit 4; }
mkdir -p "$KVH_O"; cd kvhack
arm() { local name=$1; shift
  env KVH_LOG=$KVH_O/$name.parts.jsonl "$@" timeout 330 python harness.py solutions/v10.py --per-task 1 \
    --tasks niah_single_1,qa_1 --revision $KVH_REV --out $KVH_O/$name.jsonl > $KVH_O/$name.log 2>&1
  echo "$name rc=$? $(grep -c . $KVH_O/$name.jsonl 2>/dev/null) rows; $(grep -m1 -E 'Error|error' $KVH_O/$name.log | cut -c1-200)"; }
arm lay20 KVH_KEEP=0.2 &
arm lay20c KVH_KEEP=0.2 KVH_STEP_K=0.7 KVH_STEP_V=1.2 &
arm lay100 KVH_KEEP=1.0 &
arm head20 KVH_KEEP=0.2 KVH_UNIT=head &
wait
