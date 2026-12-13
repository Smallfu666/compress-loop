#!/bin/bash
# r4-s4 job 4 (controller-assigned): P1's tier, but the low tier coded at FULL rank with a coarse step instead of a
# rank truncation (128/64 @ f6.0).  My job 1032036 showed rank truncation is a fixed-subspace bias and costs 4 items
# at 124x; a coarse step is unbiased and the low-energy coordinates fall to zero by themselves, i.e. an adaptive
# truncation with no fixed direction.  High tier unchanged (C7, rk 1280 / rv 1024 / f 2.2204), q .25, 16k only.
# Codec is P1's p1_h.py copied verbatim to r4s4c.py (not edited); control = P1's 128/64 @ f6.0 = 10.00/13 @383x.
set -uo pipefail
mkdir -p out
KEEP=/work/$USER/p1-pca145
H=/work/$USER/r4-s4
mkdir -p "$H"
REV=b968826d9c46dd6066d109eabc6255188de91218
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KVH_DATA=$KEEP/ruler
export KVH_PCA_F=2.2204

C=kvhack/solutions/r4s4c.py
echo "== codec =="
ls -l "$C" || { echo NO_CODEC; exit 1; }
echo "== assets =="
ls -l "$KEEP/assets_v1024.pt" || { echo NO_C4_BASIS; exit 1; }
python kvhack/tools/make_kvzap_assets.py "$H/kvzap.pt" > "$H/kvzap.log" 2>&1 || { echo SCORER_FAILED; tail -3 "$H/kvzap.log"; exit 1; }
python - <<'PY' || { echo ASSETS_FAILED; exit 1; }
import hashlib, os, torch
u = os.environ["USER"]
base = torch.load("/work/%s/p1-pca145/assets_v1024.pt" % u, map_location="cpu", weights_only=True)
sc = torch.load("/work/%s/r4-s4/kvzap.pt" % u, map_location="cpu", weights_only=True)
base["w"], base["b"] = sc["w"], sc["b"]
p = "/work/%s/r4-s4/assets_c.pt" % u
torch.save(base, p)
print("assets", os.path.getsize(p), "sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())
PY
A=$H/assets_c.pt

run() { n=$1; shift
  echo "== $n $(date +%H:%M:%S) =="
  env KVH_PCA_ASSETS=$A "$@" python kvhack/harness.py "$C" --lengths 16384 --per-task 1 --skip 8 --revision $REV \
    --out out/$n.jsonl > out/$n.log 2>&1
  echo "RUN $n rc=$? rows=$(wc -l < out/$n.jsonl 2>/dev/null || echo 0) $(date +%H:%M:%S)"
  tail -1 out/$n.log | cut -c1-200
}
T="KVH_H_MODE=tier KVH_H_Q=0.25"
# full stored rank on the low tier (K 1280 / V 1024), only the step varies; f13 first (the ~330x end)
run c_loFull_f85  $T KVH_H_RK_LO=1280 KVH_H_RV_LO=1024 KVH_H_F_LO=8.5
run c_loFull_f90  $T KVH_H_RK_LO=1280 KVH_H_RV_LO=1024 KVH_H_F_LO=9.0
run c_loFull_f95  $T KVH_H_RK_LO=1280 KVH_H_RV_LO=1024 KVH_H_F_LO=9.5

echo "== 4k identity =="
python kvhack/harness.py kvhack/solutions/identity.py --lengths 4096 --per-task 1 --skip 8 --revision $REV \
  --out out/ident_4k.jsonl > out/ident_4k.log 2>&1
echo "IDENT4K rc=$? rows=$(wc -l < out/ident_4k.jsonl) $(date +%H:%M:%S)"
env KVH_PCA_ASSETS=$A $T KVH_H_RK_LO=1280 KVH_H_RV_LO=1024 KVH_H_F_LO=8.0 \
  python kvhack/harness.py "$C" --lengths 4096 --per-task 1 --skip 8 --revision $REV \
  --out out/c_loFull_f8_4k.jsonl --baseline out/ident_4k.jsonl > out/c_loFull_f8_4k.log 2>&1
echo "RUN f8_4k rc=$? rows=$(wc -l < out/c_loFull_f8_4k.jsonl) $(date +%H:%M:%S)"

echo "== arms =="
python - <<'PY'
import glob, json, os
for f in sorted(glob.glob("out/c_*.jsonl")):
    r = [json.loads(l) for l in open(f)]
    if not r: continue
    s = sum(x["score"] for x in r)
    print(f"{os.path.basename(f)[:-6]:14s} score {s:5.2f}/{len(r)} "
          f"ratio {sum(x['orig'] for x in r)/sum(x['nbytes'] for x in r):7.1f} "
          f"B/token {sum(x['nbytes'] for x in r)/sum(x['n'] for x in r):6.0f} "
          f"max_t {max(x['t_total'] for x in r):5.1f}s peak {max(x['peak_gb'] for x in r):5.1f}GB "
          f"lost {','.join(x['task'] for x in r if x['score'] < 0.999)}")
PY
echo R4S4C_DONE
