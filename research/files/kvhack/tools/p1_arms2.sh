#!/bin/bash
# p1 job: six arms on the same 13 RULER 16k items, one frozen compress.py, only KVH_PCA_ASSETS / _RK / _RV / _F change.
# Goal: push the ratio up from 98x while keeping 12 of 13 points. Order is C1, C3, C2, C4, C6, C5 (most informative first).
#   C1 1280/768  f1.4211  old assets        C2 1280/768  f1.7764  old
#   C3 1280/1024 f1.4211  new assets        C4 1280/1024 f1.7764  new
#   C5 1024/1024 f1.4211  new               C6 1024/768  f1.1369  old
# Identity is not rerun: job 1030906 scored 13.00/13 on exactly these items (every task 100), so P = 100*score_sum/13.
set -uo pipefail
mkdir -p out
REV=b968826d9c46dd6066d109eabc6255188de91218
KEEP=/work/$USER/p1-pca145
OLD=$KEEP/assets.pt
NEW=$KEEP/assets_v1024.pt
C=out/p1_pca145/compress.py
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KVH_DATA=$KEEP/ruler
ls -l "$C" "$OLD" "$NEW" || { echo MISSING_INPUT; exit 1; }
echo "old $(sha256sum "$OLD" | cut -c1-16) new $(sha256sum "$NEW" | cut -c1-16)"

python -c 'import torch,sys;f,t=torch.cuda.mem_get_info();print("gpu free %.1f of %.1f GiB"%(f/2**30,t/2**30));sys.exit(3 if f < 24*2**30 else 0)' \
  || { echo GATE_GPU_BUSY; exit 3; }

run() { n=$1; assets=$2; rk=$3; rv=$4; f=$5
  echo "== $n assets=$(basename "$assets") rk=$rk rv=$rv f=$f $(date +%H:%M:%S) =="
  env KVH_PCA_ASSETS=$assets KVH_PCA_RK=$rk KVH_PCA_RV=$rv KVH_PCA_F=$f \
    python kvhack/harness.py "$C" --lengths 16384 --per-task 1 --skip 8 --revision $REV \
    --out out/$n.jsonl > out/$n.log 2>&1
  echo "RUN $n rc=$? rows=$(wc -l < out/$n.jsonl) $(date +%H:%M:%S)"
  python -c "
import json
r=[json.loads(l) for l in open('out/$n.jsonl')]
print('  first', r[0]['id'], 'bytes', r[0]['nbytes'], 'ratio %.2f' % (r[0]['orig']/r[0]['nbytes']), 'score', r[0]['score'])
" 2>/dev/null || tail -3 out/$n.log
}
run C1 "$OLD" 1280 768 1.4211
run C3 "$NEW" 1280 1024 1.4211
run C2 "$OLD" 1280 768 1.7764
run C4 "$NEW" 1280 1024 1.7764
run C6 "$OLD" 1024 768 1.1369
run C5 "$NEW" 1024 1024 1.4211

echo "== arms =="
python - <<'PY'
import json
want = {"niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
        "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2"}
base = {t: 1.0 for t in want}
cfg = {"C1": "1280/768 f1.4211 old", "C3": "1280/1024 f1.4211 new", "C2": "1280/768 f1.7764 old",
       "C4": "1280/1024 f1.7764 new", "C6": "1024/768 f1.1369 old", "C5": "1024/1024 f1.4211 new"}
rows = []
for n in ("C1", "C3", "C2", "C4", "C6", "C5"):
    try:
        r = [json.loads(l) for l in open(f"out/{n}.jsonl")]
    except FileNotFoundError:
        print(n, "no rows"); continue
    ok = {x["task"] for x in r} == want and len(r) == 13
    s = sum(x["score"] for x in r)
    ratio = sum(x["orig"] for x in r) / sum(x["nbytes"] for x in r)
    lost = [f"{x['task']} {x['score']:.2f}" for x in r if x["score"] < base[x["task"]] - 1e-9]
    rows.append((s, ratio, n))
    print(f"{n}: {cfg[n]:24s} score {s:.2f}/13 same13 {ok} P {100 * s / 13:.2f} ratio {ratio:.2f} "
          f"max_t {max(x['t_total'] for x in r):.1f}s max_c {max(x['t_compress'] for x in r):.1f}s "
          f"peak {max(x['peak_gb'] for x in r):.1f}GB losses {len(lost)}: {', '.join(lost) if lost else 'none'}")
ok = [r for r in rows if r[0] >= 12.0 - 1e-9]
if ok:
    s, ratio, n = max(ok, key=lambda x: x[1])
    print(f"WINNER {n} score {s:.2f} ratio {ratio:.2f} config {cfg[n]}")
else:
    print("WINNER none (no arm at 12/13)")
PY
echo P1_ARMS2_DONE
