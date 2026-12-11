#!/bin/bash
# v10 P table, the 16k share of the split in #41/#42: RULER 16k items, LongBench and MRCR dev items with
# ctx_tokens >= 12288, the same arms as v10_p1.sh plus identity and cand_v8g200t128 as controls.
# From the repo root inside an allocation, after tools/probe_klt.sh filled the store: bash kvhack/tools/v10_16k.sh
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_DATA=$(python -c "from huggingface_hub import snapshot_download as d; print(d('simonjegou/ruler', repo_type='dataset', revision='24adceac8a0e6532936e8d721cd9e9084d2e4686', allow_patterns=['4096/*','8192/*','16384/*']))")
test -f "$KVH_DATA/16384/test-00000-of-00001.parquet" || { echo "KVH_DATA is wrong"; exit 3; }
export KVH_O=$PWD/out KVH_AGNOSTIC=1
STORE=${KVH_STORE:-${XDG_CACHE_HOME:?}/kvh-lowrank}
test -f $STORE/klt_v1.pt -a -f $STORE/assets_kvzap.pt || { echo "bases or KVzap weights missing in the store"; exit 4; }
mkdir -p "$KVH_O"; cd kvhack
test -f data/bench2/bench2-dev.jsonl -a -f data/mrcr/mrcr-dev.jsonl || { echo "run make_bench2.py and make_mrcr.py first"; exit 4; }
# Long items only: the 4k and 8k items run on the other member's 24 GB card.
python - <<'PY'
import json, os
o = os.environ["KVH_O"]
for src, dst in (("data/bench2/bench2-dev.jsonl", "lb16k.jsonl"), ("data/mrcr/mrcr-dev.jsonl", "mrcr16k.jsonl")):
    rows = [l for l in open(src) if json.loads(l).get("ctx_tokens", 0) >= 12288]
    open(os.path.join(o, dst), "w").writelines(rows)
    print(dst, len(rows), "items")
PY
export PK=${TMPDIR:-/tmp}/pk; mkdir -p $PK
pack() { python tools/pack_v10.py --klt $STORE/klt_v1.pt --kvzap $STORE/assets_kvzap.pt --unit head --fit all --out-dir $PK/$1 "${@:2}"; }
while read -r n k sk sv; do
  pack $n KVH_KEEP=$k KVH_STEP_K=$sk KVH_STEP_V=$sv > $KVH_O/pack_$n.log 2>&1 || { tail -5 $KVH_O/pack_$n.log; exit 5; }
done <<< "h20c 0.2 1.0 1.5
h25c 0.25 1.0 1.5
h25d 0.25 1.3 2.0"
mkdir -p $PK/v8 && cp out/cand_v8g200t128/compress.py $PK/v8/ && cp $STORE/assets_kvzap.pt $PK/v8/assets.pt
grep -h "^wrote" $KVH_O/pack_h*.log | cut -c1-300
LIMIT=${V10_LIMIT:-2400}
arm() {
  local gpu=$1 set=$2 name=$3 kind=$4; shift 4
  local out=$KVH_O/${set}_$name sol=solutions/v10.py cmd
  case $kind in packed) sol=$PK/$name/compress.py ;; identity) sol=solutions/identity.py ;; v8) sol=$PK/v8/compress.py ;; esac
  case $set in
    ruler) cmd="harness.py $sol --skip 2 --per-task 2 --lengths 16384" ;;
    mrcr) cmd="tools/bench2.py --solution $sol --data $KVH_O/mrcr16k.jsonl" ;;
    lb) cmd="tools/bench2.py --solution $sol --data $KVH_O/lb16k.jsonl" ;;
  esac
  env CUDA_VISIBLE_DEVICES=$gpu KVH_ASSETS=$PK/h20c/assets.pt KVH_LOG=$out.parts.jsonl "$@" timeout $LIMIT \
    python $cmd --revision $KVH_REV --out $out.jsonl > $out.log 2>&1
  echo "$set $name rc=$? rows=$(grep -c . $out.jsonl 2>/dev/null) $(date +%H:%M:%S)"
}
export -f arm
A='KVH_STEP_K=0.5 KVH_STEP_V=0.7'; B='KVH_STEP_K=0.7 KVH_STEP_V=1.2'; D='KVH_STEP_K=1.3 KVH_STEP_V=2.0'
G=${V10_GPUS:-4}
i=0; while read -r line; do echo "$((i++ % G)) $line"; done <<LIST | xargs -P $((${V10_PER_GPU:-6} * G)) -L 1 bash -c 'arm "$@"' _
ruler identity identity
ruler v8t128 v8
ruler h20c packed
ruler h25c packed
ruler h25d packed
ruler h20a env KVH_KEEP=0.2 $A
ruler h20b env KVH_KEEP=0.2 $B
ruler h20d env KVH_KEEP=0.2 $D
ruler h20v env KVH_KEEP=0.2 KVH_STEP_K=1.0 KVH_STEP_V=2.2
ruler h25b env KVH_KEEP=0.25 $B
ruler h30d env KVH_KEEP=0.3 $D
lb identity identity
lb v8t128 v8
lb h20c packed
lb h25c packed
lb h25d packed
lb h20a env KVH_KEEP=0.2 $A
lb h20b env KVH_KEEP=0.2 $B
lb h20d env KVH_KEEP=0.2 $D
lb h20v env KVH_KEEP=0.2 KVH_STEP_K=1.0 KVH_STEP_V=2.2
lb h25b env KVH_KEEP=0.25 $B
lb h30d env KVH_KEEP=0.3 $D
mrcr identity identity
mrcr v8t128 v8
mrcr h20c packed
mrcr h25d packed
LIST
cp $PK/h20c/assets.pt $KVH_O/assets.pt && sha256sum $KVH_O/assets.pt $STORE/klt_v1.pt $STORE/assets_kvzap.pt | cut -c1-64
