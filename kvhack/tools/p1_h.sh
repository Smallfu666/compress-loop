#!/bin/bash
# p1 job: hybrid two-level PCA toward 300x. Builds the assets (C4 basis + KVzap scorer) on the node, then runs the
# arms on the 13 hard 16k items first and the 13 RULER 4k items after, in the controller's priority order.
set -uo pipefail
mkdir -p out
KEEP=/work/$USER/p1-pca145
H=/work/$USER/p1-h
mkdir -p "$H"
REV=b968826d9c46dd6066d109eabc6255188de91218
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KVH_DATA=$KEEP/ruler
export KVH_PCA_F=2.2204   # the top level is C7: rk 1280 / rv 1024 / f 2.2204

echo "== assets =="
python kvhack/tools/make_kvzap_assets.py "$H/kvzap.pt" > "$H/kvzap.log" 2>&1 || { echo SCORER_FAILED; tail -3 "$H/kvzap.log"; exit 1; }
python - <<'PY'
import os, torch
base = torch.load("/work/%s/p1-pca145/assets.pt" % os.environ["USER"], map_location="cpu", weights_only=True)
sc = torch.load("/work/%s/p1-h/kvzap.pt" % os.environ["USER"], map_location="cpu", weights_only=True)
base["w"], base["b"] = sc["w"], sc["b"]
p = "/work/%s/p1-h/assets.pt" % os.environ["USER"]
torch.save(base, p)
import hashlib
n = os.path.getsize(p)
print("assets", n, "MiB", round(n / 2**20, 2), "limit", 100 << 20, "ok", n <= (100 << 20))
print("scorer", tuple(base["w"].shape), tuple(base["b"].shape), str(base["w"].dtype))
print("sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())
PY
[ $? = 0 ] || { echo ASSETS_FAILED; exit 1; }
A=$H/assets.pt
C=kvhack/solutions/p1_h.py

run() { n=$1; shift; lens=$1; shift
  echo "== $n $* lens=$lens $(date +%H:%M:%S) =="
  env KVH_PCA_ASSETS=$A "$@" python kvhack/harness.py "$C" --lengths $lens --per-task 1 --skip 8 --revision $REV \
    --out out/$n.jsonl > out/$n.log 2>&1
  echo "RUN $n rc=$? rows=$(wc -l < out/$n.jsonl) $(date +%H:%M:%S)"
  tail -1 out/$n.log | cut -c1-200
}
D="KVH_H_MODE=drop"; T="KVH_H_MODE=tier"
run h1q40_16k 16384 $D KVH_H_Q=0.40
run h1q33_16k 16384 $D KVH_H_Q=0.33
run h2q25_16k 16384 $T KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=6.0
run h2q20_16k 16384 $T KVH_H_Q=0.20 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=6.0
run h2q33_16k 16384 $T KVH_H_Q=0.33 KVH_H_RK_LO=256 KVH_H_RV_LO=128 KVH_H_F_LO=6.0

echo "== 4k identity =="
python kvhack/harness.py kvhack/solutions/identity.py --lengths 4096 --per-task 1 --skip 8 --revision $REV \
  --out out/ident_4k.jsonl > out/ident_4k.log 2>&1
echo "IDENT4K rc=$? rows=$(wc -l < out/ident_4k.jsonl) $(date +%H:%M:%S)"
run h1q40_4k 4096 $D KVH_H_Q=0.40
run h2q25_4k 4096 $T KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=6.0

echo "== arms =="
python - <<'PY'
import glob, json, os
want = {"niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
        "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2"}
base = {t: 1.0 for t in want}
for f in sorted(glob.glob("out/h*.jsonl")):
    r = [json.loads(l) for l in open(f)]
    s = sum(x["score"] for x in r)
    ratio = sum(x["orig"] for x in r) / sum(x["nbytes"] for x in r)
    bpt = sum(x["nbytes"] for x in r) / sum(x["n"] for x in r)
    lost = [f"{x['task']} {x['score']:.2f}" for x in r if x["score"] < base.get(x["task"], 1.0) - 1e-9]
    print(f"{os.path.basename(f)[:-6]:12s} items {len(r):2d} score {s:5.2f} P {100 * s / 13:6.2f} ratio {ratio:7.2f} "
          f"B/token {bpt:6.0f} max_t {max(x['t_total'] for x in r):5.1f}s peak {max(x['peak_gb'] for x in r):5.1f}GB "
          f"losses {len(lost)}: {', '.join(lost)}")
PY
echo P1_H_DONE
