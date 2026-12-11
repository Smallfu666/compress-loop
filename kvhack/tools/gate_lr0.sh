#!/bin/bash
# Low-rank gate on two GPUs, from the repo root: bash kvhack/tools/gate_lr0.sh
# GPU 0 fits the basis while GPU 1 runs every arm that needs none; then both run the fixed-basis arms.
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_DATA=$(python -c "from huggingface_hub import snapshot_download as d; print(d('simonjegou/ruler', repo_type='dataset', revision='24adceac8a0e6532936e8d721cd9e9084d2e4686', allow_patterns=['4096/*','8192/*','16384/*']))")
test -f "$KVH_DATA/4096/test-00000-of-00001.parquet" || { echo "KVH_DATA is wrong"; exit 3; }
export KVH_O=$PWD/out KVH_AGNOSTIC=1
STORE=${XDG_CACHE_HOME:?}/kvh-lowrank
mkdir -p "$KVH_O" "$STORE"
cd kvhack
export KVH_BASIS=$STORE/basis_v1.pt

HF_HUB_OFFLINE=0 python tools/make_bench2.py > $KVH_O/make_bench2.log 2>&1 || { tail -5 $KVH_O/make_bench2.log; exit 4; }
HF_HUB_OFFLINE=0 python tools/make_mrcr.py > $KVH_O/make_mrcr.log 2>&1 || { tail -5 $KVH_O/make_mrcr.log; exit 4; }

# arm <gpu> <set> <name> [VAR=value ...]
arm() {
  local gpu=$1 set=$2 name=$3; shift 3
  local out=$KVH_O/${set}_$name sol=solutions/lr0.py cmd
  [ "$name" = identity ] && sol=solutions/identity.py
  case $set in
    ruler) cmd="harness.py $sol --per-task 2" ;;
    ruler1) cmd="harness.py $sol --per-task 1" ;;
    mrcr) cmd="tools/bench2.py --solution $sol --data data/mrcr/mrcr-dev.jsonl" ;;
    lb) cmd="tools/bench2.py --solution $sol --split dev" ;;
  esac
  env CUDA_VISIBLE_DEVICES=$gpu KVH_LOG=$out.energy.jsonl "$@" timeout 1080 \
    python $cmd --revision $KVH_REV --out $out.jsonl > $out.log 2>&1
  echo "$set $name rc=$? $(date +%H:%M:%S)"
}
export -f arm
pool() { xargs -P "$1" -L 1 bash -c 'arm "$@"' _; }

FREE='ruler identity
ruler own1400 KVH_OWN=1 KVH_RANK=1400
ruler1 own700 KVH_OWN=1 KVH_RANK=700
mrcr identity
lb identity
mrcr own1400 KVH_OWN=1 KVH_RANK=1400
lb own1400 KVH_OWN=1 KVH_RANK=1400
ruler1 pass KVH_PASS=1'
Q4='KVH_RANK=2800 KVH_BQ=4'
FIXED0="ruler f2800 KVH_RANK=2800
ruler f2800q $Q4 KVH_CQ=0.5
ruler f1400 KVH_RANK=1400
ruler1 f2800b4 $Q4
mrcr f2800q $Q4 KVH_CQ=0.5
lb f2800q $Q4 KVH_CQ=0.5
ruler1 f2800qp2 $Q4 KVH_CQ=0.5 KVH_PATCH=2 KVH_TAIL=128"
FIXED1="mrcr f2800 KVH_RANK=2800
lb f2800 KVH_RANK=2800
ruler1 f2800p2 KVH_RANK=2800 KVH_PATCH=2
ruler1 f2800kn KVH_RANK=2800 KVH_KNORM=1
ruler1 f2800kn2 KVH_RANK=2800 KVH_KNORM=2
ruler1 f700p5 KVH_RANK=700 KVH_PATCH=5
mrcr f2800qp2 $Q4 KVH_CQ=0.5 KVH_PATCH=2 KVH_TAIL=128"

FLAG=$TMPDIR/basis
gpu1() {
  echo "$FREE" | sed 's/^/1 /' | pool 5
  until [ -e $FLAG.ready ] || [ -e $FLAG.failed ]; do sleep 5; done
  [ -e $FLAG.ready ] && echo "$FIXED1" | sed 's/^/1 /' | pool 5
}
gpu1 &
# The arms without a basis are worth having even when the fit fails, so a failure waits for them.
fail() { tail -20 "$1"; touch $FLAG.failed; wait; exit "$2"; }

# A wrong file name or a shape bug must fail here, in the first minutes, not after the real fit.
smoke=$TMPDIR/smoke.pt
HF_HUB_OFFLINE=0 CUDA_VISIBLE_DEVICES=0 python tools/fit_basis.py --segments 30 --per-segment 300 --rank 64 \
  --out $smoke > $KVH_O/smoke_fit.log 2>&1 || fail $KVH_O/smoke_fit.log 5
CUDA_VISIBLE_DEVICES=0 KVH_BASIS=$smoke KVH_RANK=64 KVH_BQ=4 KVH_CQ=0.5 KVH_PATCH=2 KVH_LOG=$KVH_O/smoke.energy.jsonl \
  python harness.py solutions/lr0.py --per-task 1 --lengths 4096 --tasks niah_single_1 --revision $KVH_REV \
  --out $KVH_O/smoke.jsonl > $KVH_O/smoke.log 2>&1 || fail $KVH_O/smoke.log 5
echo "smoke ok $(date +%H:%M:%S)"

HF_HUB_OFFLINE=0 CUDA_VISIBLE_DEVICES=0 python tools/fit_basis.py --segments 96 --per-segment 2000 --rank 2800 \
  --out $KVH_BASIS --dump $KVH_O/fit.json > $KVH_O/fit.log 2>&1 || fail $KVH_O/fit.log 6
grep -v Fetching $KVH_O/fit.log | tail -22
sha256sum $KVH_BASIS | cut -c1-16
touch $FLAG.ready

echo "$FIXED0" | sed 's/^/0 /' | pool 6
wait
