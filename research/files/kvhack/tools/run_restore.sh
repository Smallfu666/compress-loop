#!/bin/bash
# RestoreKV restore rows on GM selection, panel50: smoke (2 items, decode check), then rk078, rk12, gm12.
cd ~/ivan_kvhack/sink/kvhack && . ../../compress-loop/.venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REV=b968826d9c46dd6066d109eabc6255188de91218 R=~/ivan_kvhack/sink/.runs O=~/ivan_kvhack/sink/.runs/p50
E="KVH_ASSETS=$R/s1/pk/assets.pt KVH_TAIL=16 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_TAILSTEP=0.5 KVH_PRED=0 KVH_PACK2=0 KVH_SCORE=kvzip+gm"
rm -f $O/rk_smoke.jsonl $O/rk_smoke.stats
env $E KVH_KEEP=0.078 RK_CHECK=1 RK_LOG=$O/rk_smoke.stats python tools/bench2.py --solution solutions/restore.py --data data/sub4090/panel50.jsonl --revision $REV --limit 2 --out $O/rk_smoke.jsonl > $O/rk_smoke.log 2>&1
rc=$?; echo "SMOKE rc=$rc $(date +%H:%M:%S)"; cat $O/rk_smoke.stats
[ $rc -eq 0 ] || { tail -30 $O/rk_smoke.log; echo ALL_DONE; exit 1; }
[ "$1" = smoke ] && { echo ALL_DONE; exit 0; }
for arm in "rk078:0.078:restore" "rk12:0.12:restore" "gm12:0.12:v10"; do IFS=: read n k s <<< "$arm"
  rm -f $O/$n.stats
  env $E KVH_KEEP=$k RK_LOG=$O/$n.stats python tools/bench2.py --solution solutions/$s.py --data data/sub4090/panel50.jsonl --revision $REV --out $O/$n.jsonl > $O/$n.log 2>&1
  echo "RUN $n rc=$? rows=$(grep -c . $O/$n.jsonl 2>/dev/null) $(date +%H:%M:%S)"
done
echo ALL_DONE
