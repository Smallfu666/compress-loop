#!/bin/bash
# p1 arms: does spending more bytes buy back the 16k RULER loss? Three arms on the frozen parent file, same 13 items,
# no refit and no repack -- only KVH_PCA_RK / KVH_PCA_RV / KVH_PCA_F change.
#   B1  rk 1280 / rv 512, f 1.7764   (K rank only)
#   B2  rk 1024 / rv 512, f 1.1369   (precision only, ~1219 B/token)
#   B3  rk 1280 / rv 768, f 1.1369   (both)
# The identity run of job 1030906 scored 13.00/13 on exactly these items (every task 100), so P = 100 * score_sum / 13.
set -uo pipefail
mkdir -p out
REV=b968826d9c46dd6066d109eabc6255188de91218
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KVH_DATA=/work/$USER/p1-pca145/ruler
C=out/p1_pca145/compress.py
ls -l "$C" || { echo NO_COMPRESS; exit 1; }
# assets.pt is not in git: take the one the fit job left on /work and check it is the frozen file
cp /work/$USER/p1-pca145/assets.pt out/p1_pca145/assets.pt || { echo NO_ASSETS; exit 1; }
S=$(sha256sum out/p1_pca145/assets.pt | cut -d' ' -f1)
echo "assets sha256 $S"
[ "$S" = ed3f11a2e6980aca7282b68612efca7efaf3189bf2cd994b4387b3514c634678 ] || { echo ASSETS_SHA_MISMATCH; exit 1; }

python -c 'import torch,sys;f,t=torch.cuda.mem_get_info();print("gpu free %.1f of %.1f GiB"%(f/2**30,t/2**30));sys.exit(3 if f < 24*2**30 else 0)' \
  || { echo GATE_GPU_BUSY; exit 3; }

run() { n=$1; rk=$2; rv=$3; f=$4
  echo "== $n rk=$rk rv=$rv f=$f $(date +%H:%M:%S) =="
  env KVH_PCA_RK=$rk KVH_PCA_RV=$rv KVH_PCA_F=$f \
    python kvhack/harness.py "$C" --lengths 16384 --per-task 1 --skip 8 --revision $REV \
    --out out/$n.jsonl > out/$n.log 2>&1
  echo "RUN $n rc=$? rows=$(wc -l < out/$n.jsonl) $(date +%H:%M:%S)"
  python -c "
import json
r=[json.loads(l) for l in open('out/$n.jsonl')]
print('  first', r[0]['id'], 'bytes', r[0]['nbytes'], 'ratio %.2f' % (r[0]['orig']/r[0]['nbytes']), 'score', r[0]['score'])
" 2>/dev/null || tail -3 out/$n.log
}
run B1 1280 512 1.7764
run B2 1024 512 1.1369
run B3 1280 768 1.1369

echo "== arms =="
python - <<'PY'
import json
want = {"niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
        "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2"}
base = {"niah_single_1": 1.0, "niah_single_2": 1.0, "niah_single_3": 1.0, "niah_multikey_1": 1.0,
        "niah_multikey_2": 1.0, "niah_multikey_3": 1.0, "niah_multivalue": 1.0, "niah_multiquery": 1.0,
        "vt": 1.0, "cwe": 1.0, "fwe": 1.0, "qa_1": 1.0, "qa_2": 1.0}
for n in ("B1", "B2", "B3"):
    try:
        r = [json.loads(l) for l in open(f"out/{n}.jsonl")]
    except FileNotFoundError:
        print(n, "no rows"); continue
    tasks = {x["task"] for x in r}
    ok = tasks == want and len(r) == 13
    s = sum(x["score"] for x in r)
    ratio = sum(x["orig"] for x in r) / sum(x["nbytes"] for x in r)
    lost = [f"{x['task']} {base[x['task']]:.2f}->{x['score']:.2f}" for x in r if x["score"] < base[x["task"]] - 1e-9]
    print(f"{n}: items {len(r)} same13 {ok} score {s:.2f}/13 P {100 * s / 13:.2f} ratio {ratio:.2f} "
          f"max_t {max(x['t_total'] for x in r):.1f}s max_c {max(x['t_compress'] for x in r):.1f}s "
          f"peak {max(x['peak_gb'] for x in r):.1f}GB losses {len(lost)}: {', '.join(lost) if lost else 'none'}")
PY
echo P1_ARMS_DONE
