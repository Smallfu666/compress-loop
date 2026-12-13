#!/bin/bash
# r4-s4 job: ref20's own selection (v10 _select, unit=head, keep=q) + the C7 cross-layer PCA as the row coder.
# Arms: (a) q=.20 with near-lossless rows = the identity check against ref20's 10.9/13 at 16k,
#       (b) q=.20 at the C7 rate (only the PCA's loss), (c) q=.35 / .40 at the C7 rate, (d) q=.40 at the C8 step.
# Assets: the C4 basis (rk 1280 / rv 1024) already on /work from the p1 runs, read-only, plus a freshly built KVzap
# scorer, merged under this job's own name so nothing races on a shared file.
set -uo pipefail
mkdir -p out
KEEP=/work/$USER/p1-pca145
H=/work/$USER/r4-s4
mkdir -p "$H"
REV=b968826d9c46dd6066d109eabc6255188de91218
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KVH_DATA=$KEEP/ruler

C=kvhack/solutions/r4s4.py
echo "== codec =="
ls -l "$C" || { echo NO_CODEC; exit 1; }
python - "$C" <<'PY' || { echo SPEC_FAILED; exit 1; }
import importlib.util, sys
s = importlib.util.spec_from_file_location("r4s4_probe", sys.argv[1])
print("spec", s, "loader", getattr(s, "loader", None))
PY

echo "== assets =="
ls -l "$KEEP/assets_v1024.pt" || { echo NO_C4_BASIS; exit 1; }
python kvhack/tools/make_kvzap_assets.py "$H/kvzap.pt" > "$H/kvzap.log" 2>&1 || { echo SCORER_FAILED; tail -3 "$H/kvzap.log"; exit 1; }
python - <<'PY' || { echo ASSETS_FAILED; exit 1; }
import hashlib, os, torch
u = os.environ["USER"]
base = torch.load("/work/%s/p1-pca145/assets_v1024.pt" % u, map_location="cpu", weights_only=True)
sc = torch.load("/work/%s/r4-s4/kvzap.pt" % u, map_location="cpu", weights_only=True)
base["w"], base["b"] = sc["w"], sc["b"]
p = "/work/%s/r4-s4/assets.pt" % u
torch.save(base, p)
n = os.path.getsize(p)
print("assets", n, "MiB", round(n / 2**20, 2), "limit", 100 << 20, "ok", n <= (100 << 20))
print("basis rk/rv", base["rk"], base["rv"], "scorer", tuple(base["w"].shape), "blocks", [len(b) for b in base["blocks"]])
print("sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())
PY
A=$H/assets.pt

run() { n=$1; lens=$2; base=$3; shift 3
  echo "== $n lens=$lens $* $(date +%H:%M:%S) =="
  env KVH_PCA_ASSETS=$A "$@" python kvhack/harness.py "$C" --lengths $lens --per-task 1 --skip 8 --revision $REV \
    --out out/$n.jsonl ${base:+--baseline $base} > out/$n.log 2>&1
  rc=$?
  echo "RUN $n rc=$rc rows=$(wc -l < out/$n.jsonl 2>/dev/null || echo 0) $(date +%H:%M:%S)"
  tail -1 out/$n.log | cut -c1-240
}

# --- 16k: the hard set. identity is 13/13 here, keep .20 scores 10.9.
run a_ref20_16k 16384 "" KVH_S4_Q=0.20 KVH_S4_FULL=1
run b_q20_16k   16384 "" KVH_S4_Q=0.20 KVH_PCA_F=2.2204
run c_q35_16k   16384 "" KVH_S4_Q=0.35 KVH_PCA_F=2.2204
run d_q40_16k   16384 "" KVH_S4_Q=0.40 KVH_PCA_F=2.2204
run e_q40c8_16k 16384 "" KVH_S4_Q=0.40 KVH_PCA_F=2.5362

echo "== 4k identity =="
python kvhack/harness.py kvhack/solutions/identity.py --lengths 4096 --per-task 1 --skip 8 --revision $REV \
  --out out/ident_4k.jsonl > out/ident_4k.log 2>&1
echo "IDENT4K rc=$? rows=$(wc -l < out/ident_4k.jsonl) $(date +%H:%M:%S)"

run a_ref20_4k 4096 out/ident_4k.jsonl KVH_S4_Q=0.20 KVH_S4_FULL=1
run c_q35_4k   4096 out/ident_4k.jsonl KVH_S4_Q=0.35 KVH_PCA_F=2.2204
run d_q40_4k   4096 out/ident_4k.jsonl KVH_S4_Q=0.40 KVH_PCA_F=2.2204
run e_q40c8_4k 4096 out/ident_4k.jsonl KVH_S4_Q=0.40 KVH_PCA_F=2.5362

echo "== arms =="
python - <<'PY'
import glob, json, os
for f in sorted(glob.glob("out/[abcde]*.jsonl")):
    r = [json.loads(l) for l in open(f)]
    if not r:
        continue
    s = sum(x["score"] for x in r)
    ratio = sum(x["orig"] for x in r) / sum(x["nbytes"] for x in r)
    bpt = sum(x["nbytes"] for x in r) / sum(x["n"] for x in r)
    lost = [f"{x['task']}" for x in r if x["score"] < 0.999]
    print(f"{os.path.basename(f)[:-6]:14s} items {len(r):2d} score {s:5.2f}/{len(r)} ratio {ratio:7.1f} "
          f"B/token {bpt:6.0f} max_t {max(x['t_total'] for x in r):5.1f}s peak {max(x['peak_gb'] for x in r):5.1f}GB "
          f"lost {len(lost)}: {','.join(lost)}")
PY
cp "$A" out/assets_r4s4.pt
sha256sum out/assets_r4s4.pt "$C"
echo R4S4_DONE
