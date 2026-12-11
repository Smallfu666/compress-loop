#!/bin/bash
# cand_v8g200t128 with and without a per-layer floor of 0.05 (#35), on RULER dev2 + dev3, bench2 LongBench dev and
# MRCR dev, with identity on the bench2 sets. Two GPUs, from the repo root: bash kvhack/tools/v8_floor.sh
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_DATA=$(HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as d; print(d('simonjegou/ruler', repo_type='dataset', revision='24adceac8a0e6532936e8d721cd9e9084d2e4686', allow_patterns=['4096/*','8192/*','16384/*']))")
test -f "$KVH_DATA/4096/test-00000-of-00001.parquet" || { echo "KVH_DATA is wrong"; exit 3; }
export KVH_O=$PWD/out KVH_AGNOSTIC=1
mkdir -p "$KVH_O"; cd kvhack
HF_HUB_OFFLINE=0 python tools/make_bench2.py > $KVH_O/make_bench2.log 2>&1 || { tail -5 $KVH_O/make_bench2.log; exit 4; }
HF_HUB_OFFLINE=0 python tools/make_mrcr.py > $KVH_O/make_mrcr.log 2>&1 || { tail -5 $KVH_O/make_mrcr.log; exit 4; }
for c in cand_v8g200t128 cand_v8g200t128_f05; do
  HF_HUB_OFFLINE=0 python tools/make_kvzap_assets.py out/$c/assets.pt > $KVH_O/assets_$c.log 2>&1 || { tail -5 $KVH_O/assets_$c.log; exit 4; }
done
sha256sum out/cand_v8g200t128*/compress.py out/cand_v8g200t128/assets.pt | cut -c1-12
arm() {
  local gpu=$(($1 % ${V8F_GPUS:-2})) set=$2 name=$3 sol=$4 out=$KVH_O/${2}_$3 cmd
  case $set in
    d2) cmd="harness.py $sol --skip 2 --per-task 2" ;;
    d3) cmd="harness.py $sol --skip 4 --per-task 2" ;;
    lb) cmd="tools/bench2.py --solution $sol --split dev" ;;
    mrcr) cmd="tools/bench2.py --solution $sol --data data/mrcr/mrcr-dev.jsonl" ;;
  esac
  env CUDA_VISIBLE_DEVICES=$gpu timeout 2700 python $cmd --revision $KVH_REV --out $out.jsonl > $out.log 2>&1
  echo "$set $name rc=$? rows=$(grep -c . $out.jsonl 2>/dev/null) $(date +%H:%M:%S)"
}
export -f arm
xargs -P ${V8F_PAR:-10} -L 1 bash -c 'arm "$@"' _ <<LIST
0 d2 v8t128 out/cand_v8g200t128/compress.py
0 d3 v8t128 out/cand_v8g200t128/compress.py
0 lb v8t128 out/cand_v8g200t128/compress.py
0 mrcr v8t128 out/cand_v8g200t128/compress.py
0 lb identity solutions/identity.py
1 d2 f05 out/cand_v8g200t128_f05/compress.py
1 d3 f05 out/cand_v8g200t128_f05/compress.py
1 lb f05 out/cand_v8g200t128_f05/compress.py
1 mrcr f05 out/cand_v8g200t128_f05/compress.py
1 mrcr identity solutions/identity.py
LIST
