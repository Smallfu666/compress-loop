#!/bin/bash
# v10 P table on four GPUs, from the repo root: bash kvhack/tools/v10_p1.sh
# Arms marked "packed" run the baked compress.py + int8 assets.pt, i.e. the files a submission would carry.
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_DATA=$(python -c "from huggingface_hub import snapshot_download as d; print(d('simonjegou/ruler', repo_type='dataset', revision='24adceac8a0e6532936e8d721cd9e9084d2e4686', allow_patterns=['4096/*','8192/*','16384/*']))")
test -f "$KVH_DATA/4096/test-00000-of-00001.parquet" || { echo "KVH_DATA is wrong"; exit 3; }
export KVH_O=$PWD/out KVH_AGNOSTIC=1
STORE=${XDG_CACHE_HOME:?}/kvh-lowrank
test -f $STORE/klt_v1.pt -a -f $STORE/assets_kvzap.pt || { echo "bases or KVzap weights missing in the store"; exit 4; }
mkdir -p "$KVH_O"; cd kvhack
export PK=$TMPDIR/pk; mkdir -p $PK
# V10_MINI=1: one GPU, 39 RULER items, five arms; a first look that also proves the packed files on real data.
MINI=${V10_MINI:-0}
export PT=$((2 - MINI)) LIMIT=$((750 - 330 * MINI))
[ $MINI = 1 ] || (HF_HUB_OFFLINE=0 python tools/make_bench2.py > $KVH_O/make_bench2.log 2>&1 && HF_HUB_OFFLINE=0 python tools/make_mrcr.py > $KVH_O/make_mrcr.log 2>&1) &
pack() { python tools/pack_v10.py --klt $STORE/klt_v1.pt --kvzap $STORE/assets_kvzap.pt --unit $1 --fit all --out-dir $2 "${@:3}"; }
pack head $PK/head > $KVH_O/pack_head.log 2>&1 &
pack layer $PK/c25b KVH_KEEP=0.25 KVH_STEP_K=0.7 KVH_STEP_V=1.2 > $KVH_O/pack_c25b.log 2>&1 || { tail -5 $KVH_O/pack_c25b.log; exit 5; }
for spec in "c20b 0.2 0.7 1.2" "c25c 0.25 1.0 1.5"; do set -- $spec
  pack layer $PK/$1 KVH_KEEP=$2 KVH_STEP_K=$3 KVH_STEP_V=$4 > $KVH_O/pack_$1.log 2>&1 || { tail -5 $KVH_O/pack_$1.log; exit 5; }
  cmp $PK/$1/assets.pt $PK/c25b/assets.pt || { echo "assets differ between packs"; exit 5; }
done
wait
test -f $PK/head/assets.pt || { tail -5 $KVH_O/pack_head.log; exit 5; }
[ $MINI = 1 ] || test -f data/mrcr/mrcr-dev.jsonl || { tail -5 $KVH_O/pack_head.log $KVH_O/make_mrcr.log; exit 5; }
for c in c25b c20b c25c; do mkdir -p $KVH_O/cand_$c && cp $PK/$c/compress.py $KVH_O/cand_$c/; done
grep -h "^wrote" $KVH_O/pack_c25b.log $KVH_O/pack_c20b.log $KVH_O/pack_c25c.log | cut -c1-400

# arm <gpu> <set> <name> <layer|head|packed> [VAR=value ...]
arm() {
  local gpu=$1 set=$2 name=$3 kind=$4; shift 4
  local out=$KVH_O/${set}_$name sol=solutions/v10.py cmd assets=$PK/c25b/assets.pt
  [ $kind = head ] && assets=$PK/head/assets.pt
  [ $kind = packed ] && sol=$PK/$name/compress.py
  case $set in
    ruler) cmd="harness.py $sol --skip 2 --per-task $PT" ;;
    mrcr) cmd="tools/bench2.py --solution $sol --data data/mrcr/mrcr-dev.jsonl" ;;
    lb) cmd="tools/bench2.py --solution $sol --split dev" ;;
  esac
  env CUDA_VISIBLE_DEVICES=$gpu KVH_ASSETS=$assets KVH_LOG=$out.parts.jsonl "$@" timeout $LIMIT \
    python $cmd --revision $KVH_REV --out $out.jsonl > $out.log 2>&1
  echo "$set $name rc=$? rows=$(grep -c . $out.jsonl 2>/dev/null) $(date +%H:%M:%S)"
}
export -f arm
A='KVH_STEP_K=0.5 KVH_STEP_V=0.7'; B='KVH_STEP_K=0.7 KVH_STEP_V=1.2'; F='KVH_STEP_K=0.15 KVH_STEP_V=0.2'
if [ $MINI = 1 ]; then xargs -P 5 -L 1 bash -c 'arm "$@"' _ <<LIST
0 ruler c25b packed
0 ruler c20a layer KVH_KEEP=0.2 $A
0 ruler h20a head KVH_KEEP=0.2 $A
0 ruler sel_layer layer KVH_KEEP=0.2 $F
0 ruler sel_head head KVH_KEEP=0.2 $F
LIST
exit 0; fi
xargs -P 20 -L 1 bash -c 'arm "$@"' _ <<LIST
0 mrcr c25b packed
1 mrcr c25c packed
2 mrcr h20a head KVH_KEEP=0.2 $A
3 ruler c25b packed
0 ruler c20b packed
1 ruler c25c packed
2 ruler c25a layer KVH_KEEP=0.25 $A
3 ruler c20a layer KVH_KEEP=0.2 $A
0 ruler h20a head KVH_KEEP=0.2 $A
1 ruler h20b head KVH_KEEP=0.2 $B
2 ruler sel_layer layer KVH_KEEP=0.2 $F
3 ruler sel_head head KVH_KEEP=0.2 $F
0 lb c25b packed
1 lb c20b packed
2 lb c25c packed
3 lb c25a layer KVH_KEEP=0.25 $A
0 lb c20a layer KVH_KEEP=0.2 $A
1 lb h20a head KVH_KEEP=0.2 $A
2 lb h20b head KVH_KEEP=0.2 $B
LIST
# Last, so a failed copy cannot cost the tables: the int8 assets every packed candidate shares.
cp $PK/c25b/assets.pt $KVH_O/assets.pt && sha256sum $KVH_O/assets.pt | cut -c1-64
