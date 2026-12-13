#!/bin/bash
# coder agent (#152): refit 758's full-coder predictor (previous-layer VK + 3-pass linear temporal) on 6 WikiText windows,
# pack assets, check the basis equals 5c31547, smoke 2 items, then gm078full on panel50.
cd ~/ivan_kvhack/sink && . ../compress-loop/.venv/bin/activate && cd kvhack
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=~/ivan_kvhack/kvh-store F=~/ivan_kvhack/sink/.runs/full O=~/ivan_kvhack/sink/.runs/p50 REV=b968826d9c46dd6066d109eabc6255188de91218
mkdir -p $F
if [ ! -s $F/pk/assets.pt ]; then
  echo "FIT start $(date +%H:%M:%S)"
  KVH_TAIL=128 KVH_MASKMODE=normal python -u tools/fit_pred.py --klt $S/klt_v1.pt --kvzap $S/assets_kvzap.pt --order VK --layers previous --ctx-temporal linear --out $F/pred_prev_t3.pt > $F/fit.log 2>&1
  echo "FIT rc=$? $(date +%H:%M:%S)"
  KVH_TAIL=128 python tools/pack_v10.py --klt $S/klt_v1.pt --kvzap $S/assets_kvzap.pt --unit head --fit all --out-dir $F/pk \
    --pred $F/pred_prev_t3.pt --pred-previous-layer KVH_PRED=ctx KVH_CTX_TABLES=archive KVH_CTX_BUCKETS=16 KVH_CTX_SCALE_BUCKETS=1 \
    KVH_CTX_PASSES=3 KVH_PACK2=1 KVH_SIDE=1 KVH_KEEP=0.2 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_TAIL=128 KVH_TAILSTEP=0.5 KVH_SCORE=kvzap > $F/pack.log 2>&1
  echo "PACK rc=$? $(date +%H:%M:%S)"; tail -2 $F/pack.log
fi
python ~/ivan_kvhack/sink/cmpassets.py $F/pk/assets.pt ~/ivan_kvhack/sink/.runs/s1/pk/assets.pt | tee $F/cmp.log
grep -q BASIS_OK $F/cmp.log || { echo "BASIS mismatch, stop"; echo ALL_DONE; exit 1; }
FULL="KVH_ASSETS=$F/pk/assets.pt KVH_SCORE=kvzip+gm KVH_KEEP=0.078 KVH_TAIL=16 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_TAILSTEP=0.5 KVH_PRED=ctx KVH_CTX_TABLES=archive KVH_CTX_BUCKETS=16 KVH_CTX_SCALE_BUCKETS=1 KVH_CTX_PASSES=3 KVH_CTX_MODEL=archive KVH_PACK2=1 KVH_SIDE=1"
env $FULL python tools/bench2.py --solution solutions/v10.py --data data/sub4090/panel50.jsonl --revision $REV --limit 2 --out $O/gm078full_smoke.jsonl > $O/gm078full_smoke.log 2>&1
echo "SMOKE rc=$? $(date +%H:%M:%S)"
python3 - $O <<'PY' | tee $F/smoke.chk
import json, sys
o = sys.argv[1]
a = {r["id"]: r for r in map(json.loads, open(f"{o}/gm078.jsonl"))}
b = [json.loads(l) for l in open(f"{o}/gm078full_smoke.jsonl")]
ok = len(b) == 2 and all(r["t_compress"] < 60 for r in b)
for r in b:
    print(r["id"][:50], "tc %.1f td %.1f" % (r["t_compress"], r["t_decompress"]), "bytes", a[r["id"]]["nbytes"], "->", r["nbytes"], "same_pred", r["pred"] == a[r["id"]]["pred"])
print("SMOKE_OK" if ok else "SMOKE_FAIL")
PY
grep -q SMOKE_OK $F/smoke.chk || { echo ALL_DONE; exit 1; }
env $FULL python tools/bench2.py --solution solutions/v10.py --data data/sub4090/panel50.jsonl --revision $REV --out $O/gm078full.jsonl > $O/gm078full.log 2>&1
echo "RUN gm078full rc=$? rows=$(grep -c . $O/gm078full.jsonl) $(date +%H:%M:%S)"
echo ALL_DONE
