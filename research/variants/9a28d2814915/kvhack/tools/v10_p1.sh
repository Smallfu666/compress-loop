#!/bin/bash
# v10 P table on four GPUs, from the repo root: bash kvhack/tools/v10_p1.sh
# Arms marked "packed" run the baked compress.py + int8 assets.pt, i.e. the files a submission would carry.
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_DATA=$(python -c "from huggingface_hub import snapshot_download as d; print(d('simonjegou/ruler', repo_type='dataset', revision='24adceac8a0e6532936e8d721cd9e9084d2e4686', allow_patterns=['4096/*','8192/*','16384/*']))")
test -f "$KVH_DATA/4096/test-00000-of-00001.parquet" || { echo "KVH_DATA is wrong"; exit 3; }
export KVH_O=$PWD/out KVH_AGNOSTIC=1
STORE=${KVH_STORE:-${XDG_CACHE_HOME:?}/kvh-lowrank}
test -f $STORE/klt_v1.pt -a -f $STORE/assets_kvzap.pt || { echo "bases or KVzap weights missing in the store"; exit 4; }
mkdir -p "$KVH_O"; cd kvhack
export PK=${TMPDIR:-/tmp}/pk; mkdir -p $PK
# V10_MINI=1: one GPU, 39 RULER items, three arms; a first look that also proves the packed files on real data.
MINI=${V10_MINI:-0}
export PT=$((2 - MINI)) LIMIT=${V10_LIMIT:-750}
[ $MINI = 1 ] || (HF_HUB_OFFLINE=0 python tools/make_bench2.py > $KVH_O/make_bench2.log 2>&1 && HF_HUB_OFFLINE=0 python tools/make_mrcr.py > $KVH_O/make_mrcr.log 2>&1) &
pack() { python tools/pack_v10.py --klt $STORE/klt_v1.pt --kvzap $STORE/assets_kvzap.pt --unit head --fit all --out-dir $PK/$1 "${@:2}"; }
# name keep stepK stepV: the candidates that run as packed files
CANDS="h20c 0.2 1.0 1.5
h25c 0.25 1.0 1.5
h25d 0.25 1.3 2.0"
while read -r n k sk sv; do
  pack $n KVH_KEEP=$k KVH_STEP_K=$sk KVH_STEP_V=$sv > $KVH_O/pack_$n.log 2>&1 || { tail -5 $KVH_O/pack_$n.log; exit 5; }
  mkdir -p $KVH_O/cand_$n && cp $PK/$n/compress.py $KVH_O/cand_$n/
done <<< "$CANDS"
cmp $PK/h20c/assets.pt $PK/h25d/assets.pt || { echo "assets differ between packs"; exit 5; }
wait
[ $MINI = 1 ] || test -f data/mrcr/mrcr-dev.jsonl || { tail -5 $KVH_O/make_mrcr.log; exit 5; }
grep -h "^wrote" $KVH_O/pack_h*.log | cut -c1-400

# arm <gpu> <set> <name> <env|packed> [VAR=value ...]
arm() {
  local gpu=$1 set=$2 name=$3 kind=$4; shift 4
  local out=$KVH_O/${set}_$name sol=solutions/v10.py cmd
  [ $kind = packed ] && sol=$PK/$name/compress.py
  case $set in
    ruler) cmd="harness.py $sol --skip 2 --per-task $PT" ;;
    mrcr) cmd="tools/bench2.py --solution $sol --data data/mrcr/mrcr-dev.jsonl" ;;
    lb) cmd="tools/bench2.py --solution $sol --split dev" ;;
  esac
  env CUDA_VISIBLE_DEVICES=$gpu KVH_ASSETS=$PK/h20c/assets.pt KVH_LOG=$out.parts.jsonl "$@" timeout $LIMIT \
    python $cmd --revision $KVH_REV --out $out.jsonl > $out.log 2>&1
  echo "$set $name rc=$? rows=$(grep -c . $out.jsonl 2>/dev/null) $(date +%H:%M:%S)"
}
export -f arm
A='KVH_STEP_K=0.5 KVH_STEP_V=0.7'; B='KVH_STEP_K=0.7 KVH_STEP_V=1.2'; D='KVH_STEP_K=1.3 KVH_STEP_V=2.0'
if [ $MINI = 1 ]; then xargs -P 3 -L 1 bash -c 'arm "$@"' _ <<LIST
0 ruler h20c packed
0 ruler h20a env KVH_KEEP=0.2 $A
0 ruler h25d packed
LIST
exit 0; fi
# GPUs come from V10_GPUS (default 4); each takes five runs at a time.
G=${V10_GPUS:-4}
i=0; while read -r line; do echo "$((i++ % G)) $line"; done <<LIST | xargs -P $((5 * G)) -L 1 bash -c 'arm "$@"' _
mrcr h20c packed
mrcr h25d packed
ruler h20c packed
ruler h25c packed
ruler h25d packed
ruler h20a env KVH_KEEP=0.2 $A
ruler h20b env KVH_KEEP=0.2 $B
ruler h20d env KVH_KEEP=0.2 $D
ruler h20v env KVH_KEEP=0.2 KVH_STEP_K=1.0 KVH_STEP_V=2.2
ruler h25b env KVH_KEEP=0.25 $B
ruler h30d env KVH_KEEP=0.3 $D
lb h20c packed
lb h25c packed
lb h25d packed
lb h20a env KVH_KEEP=0.2 $A
lb h20b env KVH_KEEP=0.2 $B
lb h20d env KVH_KEEP=0.2 $D
lb h20v env KVH_KEEP=0.2 KVH_STEP_K=1.0 KVH_STEP_V=2.2
lb h25b env KVH_KEEP=0.25 $B
lb h30d env KVH_KEEP=0.3 $D
LIST
# Last, so a failed copy cannot cost the tables: the int8 assets every packed candidate shares.
cp $PK/h20c/assets.pt $KVH_O/assets.pt && sha256sum $KVH_O/assets.pt | cut -c1-64
