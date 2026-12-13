#!/bin/bash
# #158: H0 (PCA base + GM .078 rows) then, if H0 passes its frozen rule, H1 (PCA base + GM .025 rows). Plain coder.
cd ~/ivan_kvhack/sink/kvhack && . ../../compress-loop/.venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REV=b968826d9c46dd6066d109eabc6255188de91218 W=~/ivan_kvhack/sink/.runs/pca H=~/ivan_kvhack/sink/.runs/hyb O=~/ivan_kvhack/sink/.runs/p50
mkdir -p $W $H
echo "START $(date +%H:%M:%S)"
[ -f $W/assets.pt ] || python tools/pca_fit.py fit --assets $W/assets.pt --maxtok 8192 --rmax 1024 > $W/fit_hyb.log 2>&1
echo "FIT rc=$? $(date +%H:%M:%S)"
python tools/pca_fit.py an --assets $W/assets.pt --maxtok 8192 --rtot 320 --targets 480,800 --out $H/an.json > $H/an.log 2>&1
echo "AN rc=$? $(date +%H:%M:%S)"; grep -E "TARGET" $H/an.log
J() { python -c "import json;a=json.load(open('$H/an.json'));print($1)"; }
RK=$(J "a['rk']"); RV=$(J "a['rv']"); F480=$(J "round(a['targets']['480']['f'],4)")
echo "RK=$RK RV=$RV F480=$F480"
G="KVH_ASSETS=$HOME/ivan_kvhack/sink/.runs/s1/pk/assets.pt KVH_TAIL=16 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_TAILSTEP=0.5 KVH_PRED=0 KVH_PACK2=0 KVH_SCORE=kvzip+gm"
P="KVH_PCA_ASSETS=$W/assets.pt KVH_PCA_RK=$RK KVH_PCA_RV=$RV KVH_PCA_F=$F480"
run() { n=$1; k=$2; shift 2
  env $G $P KVH_KEEP=$k KVH_HYB_LOG=$H/$n.bytes.jsonl python tools/bench2.py --solution solutions/hybrid.py \
    --data data/sub4090/panel50.jsonl --revision $REV --out $O/$n.jsonl "$@" > $O/$n.log 2>&1
  echo "RUN $n keep=$k rc=$? rows=$(grep -c . $O/$n.jsonl 2>/dev/null) $(date +%H:%M:%S)"; }
rm -f $H/*.bytes.jsonl
run hybsmoke 0.078 --limit 2; tail -3 $O/hybsmoke.log | cut -c1-300; cat $H/hybsmoke.bytes.jsonl
run hyb078 0.078
cd ~/ivan_kvhack/sink && python3 an50.py gm078 hyb078 | tail -2
GO=$(python3 - <<'PY'
import re, subprocess
o = subprocess.run(["python3", "an50.py", "hyb078"], capture_output=True, text=True).stdout.splitlines()[-1]
v = dict((m.group(1), float(m.group(2))) for m in re.finditer(r"(RL|LB|MRCR) n=\s*\d+ P=\s*([\d.]+)", o))
print("1" if v.get("RL", 0) >= 80 and v.get("LB", 0) >= 64 and v.get("MRCR", 0) >= 30.77 else "0")
PY
)
echo "H0_PASS=$GO"
if [ "$GO" = "1" ]; then cd kvhack; run hyb025 0.025; cd ~/ivan_kvhack/sink && python3 an50.py gm078 hyb078 hyb025 | tail -3; fi
echo ALL_DONE
