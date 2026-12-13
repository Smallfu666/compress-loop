#!/bin/bash
# p1 job: the two-level PCA hybrid toward 300x. $1 = h1 (drop positions) or h2 (degrade the tail, drop nothing).
# Assets = the C4 basis (V stored 1024) + the KVzap linear scorer, built here under a per-mode name so two jobs do not
# race on one file. 16k arms first (the hard set, identity known 13/13), then the RULER 4k sweep against a fresh identity.
set -uo pipefail
MODE=${1:?usage: p1_h.sh h1|h2}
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
python - "$MODE" <<'PY'
import hashlib, os, sys, torch
u = os.environ["USER"]
base = torch.load("/work/%s/p1-pca145/assets_v1024.pt" % u, map_location="cpu", weights_only=True)
sc = torch.load("/work/%s/p1-h/kvzap.pt" % u, map_location="cpu", weights_only=True)
base["w"], base["b"] = sc["w"], sc["b"]
p = "/work/%s/p1-h/assets_%s.pt" % (u, sys.argv[1])
torch.save(base, p)
n = os.path.getsize(p)
print("assets", n, "MiB", round(n / 2**20, 2), "limit", 100 << 20, "ok", n <= (100 << 20))
print("basis rk/rv", base["rk"], base["rv"], "scorer", tuple(base["w"].shape))
print("sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())
PY
[ $? = 0 ] || { echo ASSETS_FAILED; exit 1; }
A=$H/assets_$MODE.pt
C=kvhack/solutions/p1_h.py

run() { n=$1; lens=$2; base=$3; shift 3
  echo "== $n lens=$lens $* $(date +%H:%M:%S) =="
  env KVH_PCA_ASSETS=$A "$@" python kvhack/harness.py "$C" --lengths $lens --per-task 1 --skip 8 --revision $REV \
    --out out/$n.jsonl ${base:+--baseline $base} > out/$n.log 2>&1
  rc=$?
  rows=$(wc -l < out/$n.jsonl 2>/dev/null || echo 0)
  echo "RUN $n rc=$rc rows=$rows $(date +%H:%M:%S)"
  tail -1 out/$n.log | cut -c1-260
}

if [ "$MODE" = h1 ]; then
  D="KVH_H_MODE=drop"
  run h1q25_16k 16384 ""      $D KVH_H_Q=0.25
  run h1q33_16k 16384 ""      $D KVH_H_Q=0.33
  run h1q40_16k 16384 ""      $D KVH_H_Q=0.40
  run h1q50_16k 16384 ""      $D KVH_H_Q=0.50
  echo "== 4k identity =="
  python kvhack/harness.py kvhack/solutions/identity.py --lengths 4096 --per-task 1 --skip 8 --revision $REV \
    --out out/ident_4k.jsonl > out/ident_4k.log 2>&1
  echo "IDENT4K rc=$? rows=$(wc -l < out/ident_4k.jsonl) $(date +%H:%M:%S)"
  run h1q25_4k 4096 out/ident_4k.jsonl $D KVH_H_Q=0.25
  run h1q33_4k 4096 out/ident_4k.jsonl $D KVH_H_Q=0.33
  run h1q40_4k 4096 out/ident_4k.jsonl $D KVH_H_Q=0.40
elif [ "$MODE" = h2b ]; then
  T="KVH_H_MODE=tier"
  run b_q25lo64f3_16k  16384 "" $T KVH_H_Q=0.25 KVH_H_RK_LO=64  KVH_H_RV_LO=32 KVH_H_F_LO=3.0
  run b_q25lo128f3_16k 16384 "" $T KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=3.0
  run b_q33lo64f3_16k  16384 "" $T KVH_H_Q=0.33 KVH_H_RK_LO=64  KVH_H_RV_LO=32 KVH_H_F_LO=3.0
  run b_q20lo128f3_16k 16384 "" $T KVH_H_Q=0.20 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=3.0
  echo "== 4k identity =="
  python kvhack/harness.py kvhack/solutions/identity.py --lengths 4096 --per-task 1 --skip 8 --revision $REV \
    --out out/ident_4k.jsonl > out/ident_4k.log 2>&1
  echo "IDENT4K rc=$? rows=$(wc -l < out/ident_4k.jsonl) $(date +%H:%M:%S)"
  run b_q25lo128f3_4k 4096 out/ident_4k.jsonl $T KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=3.0
  run b_q33lo64f3_4k  4096 out/ident_4k.jsonl $T KVH_H_Q=0.33 KVH_H_RK_LO=64  KVH_H_RV_LO=32 KVH_H_F_LO=3.0
  cp "$A" out/assets_merged.pt   # hand the merged assets back with the results
elif [ "$MODE" = h2c ]; then
  T="KVH_H_MODE=tier"
  run c_q25lo128f2_16k 16384 "" $T KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=2.0
  run c_q25lo64f2_16k  16384 "" $T KVH_H_Q=0.25 KVH_H_RK_LO=64  KVH_H_RV_LO=32 KVH_H_F_LO=2.0
  run c_q33lo128f3top17764_16k 16384 "" $T KVH_H_Q=0.33 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=3.0 KVH_PCA_F=1.7764
  run c_q50lo64f3_16k  16384 "" $T KVH_H_Q=0.50 KVH_H_RK_LO=64  KVH_H_RV_LO=32 KVH_H_F_LO=3.0
  echo "== 4k identity =="
  python kvhack/harness.py kvhack/solutions/identity.py --lengths 4096 --per-task 1 --skip 8 --revision $REV \
    --out out/ident_4k.jsonl > out/ident_4k.log 2>&1
  echo "IDENT4K rc=$? rows=$(wc -l < out/ident_4k.jsonl) $(date +%H:%M:%S)"
  run c_q25lo128f2_4k 4096 out/ident_4k.jsonl $T KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=2.0
  run c_q33lo128f3top17764_4k 4096 out/ident_4k.jsonl $T KVH_H_Q=0.33 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=3.0 KVH_PCA_F=1.7764
elif [ "$MODE" = h2d ]; then
  T="KVH_H_MODE=tier"
  # 4k first: this is the set that collapsed. q=1.0 is the uniform C7 fallback the controller proposed.
  echo "== 4k identity =="
  python kvhack/harness.py kvhack/solutions/identity.py --lengths 4096 --per-task 1 --skip 8 --revision $REV \
    --out out/ident_4k.jsonl > out/ident_4k.log 2>&1
  echo "IDENT4K rc=$? rows=$(wc -l < out/ident_4k.jsonl) $(date +%H:%M:%S)"
  run d_uniform_4k     4096 out/ident_4k.jsonl $T KVH_H_Q=1.0  KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=3.0
  run d_q25min2k_4k    4096 out/ident_4k.jsonl $T KVH_H_Q=0.25 KVH_H_MIN_TOP=2048 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=3.0
  run d_q25min2kt64_4k 4096 out/ident_4k.jsonl $T KVH_H_Q=0.25 KVH_H_MIN_TOP=2048 KVH_H_TAIL=64 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=3.0
  run d_q50t64_4k      4096 out/ident_4k.jsonl $T KVH_H_Q=0.50 KVH_H_TAIL=64 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=3.0
  # 16k controls for the same knobs
  run d_q25t64_16k     16384 "" $T KVH_H_Q=0.25 KVH_H_TAIL=64 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=3.0
  run d_q25min2kt64_16k 16384 "" $T KVH_H_Q=0.25 KVH_H_MIN_TOP=2048 KVH_H_TAIL=64 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=3.0
  cp "$A" out/assets_merged.pt
elif [ "$MODE" = h2e ]; then
  R="KVH_H_MODE=drop_ref"
  RC="KVH_H_MODE=refcheck"
  export KVH_H_REF=kvhack/out/k19_758/compress.py
  run e_ref20_16k  16384 "" $RC KVH_H_Q=0.20
  run e_q30_16k    16384 "" $R KVH_H_Q=0.30
  run e_q35_16k    16384 "" $R KVH_H_Q=0.35
  run e_q40_16k    16384 "" $R KVH_H_Q=0.40
  echo "== 4k identity =="
  python kvhack/harness.py kvhack/solutions/identity.py --lengths 4096 --per-task 1 --skip 8 --revision $REV \
    --out out/ident_4k.jsonl > out/ident_4k.log 2>&1
  echo "IDENT4K rc=$? rows=$(wc -l < out/ident_4k.jsonl) $(date +%H:%M:%S)"
  run e_ref20_4k  4096 out/ident_4k.jsonl $RC KVH_H_Q=0.20
  run e_q35_4k    4096 out/ident_4k.jsonl $R KVH_H_Q=0.35
  run e_q40_4k    4096 out/ident_4k.jsonl $R KVH_H_Q=0.40
  cp "$A" out/assets_merged.pt
elif [ "$MODE" = h2f ]; then
  R="KVH_H_MODE=drop_ref"
  T="KVH_H_MODE=tier"
  run f_q45_16k    16384 "" $R KVH_H_Q=0.45
  run f_q50_16k    16384 "" $R KVH_H_Q=0.50
  run f_tq30lo64_16k 16384 "" $T KVH_H_Q=0.30 KVH_H_RK_LO=64 KVH_H_RV_LO=32 KVH_H_F_LO=6.0
  run f_tq35lo32_16k 16384 "" $T KVH_H_Q=0.35 KVH_H_RK_LO=32 KVH_H_RV_LO=16 KVH_H_F_LO=6.0
  echo "== 4k identity =="
  python kvhack/harness.py kvhack/solutions/identity.py --lengths 4096 --per-task 1 --skip 8 --revision $REV \
    --out out/ident_4k.jsonl > out/ident_4k.log 2>&1
  echo "IDENT4K rc=$? rows=$(wc -l < out/ident_4k.jsonl) $(date +%H:%M:%S)"
  run f_q45_4k    4096 out/ident_4k.jsonl $R KVH_H_Q=0.45
  run f_tq30lo64_4k 4096 out/ident_4k.jsonl $T KVH_H_Q=0.30 KVH_H_RK_LO=64 KVH_H_RV_LO=32 KVH_H_F_LO=6.0
  cp "$A" out/assets_merged.pt
elif [ "$MODE" = h2g ]; then
  T="KVH_H_MODE=tier"
  # how coarse can a uniform item be at 4k before the needles go, and does the length rule keep 16k intact?
  echo "== 4k identity =="
  python kvhack/harness.py kvhack/solutions/identity.py --lengths 4096 --per-task 1 --skip 8 --revision $REV \
    --out out/ident_4k.jsonl > out/ident_4k.log 2>&1
  echo "IDENT4K rc=$? rows=$(wc -l < out/ident_4k.jsonl) $(date +%H:%M:%S)"
  run g_u2204_4k 4096 out/ident_4k.jsonl $T KVH_H_Q=1.0 KVH_PCA_F=2.2204
  run g_u2536_4k 4096 out/ident_4k.jsonl $T KVH_H_Q=1.0 KVH_PCA_F=2.5362
  run g_u3104_4k 4096 out/ident_4k.jsonl $T KVH_H_Q=1.0 KVH_PCA_F=3.1036
  run g_rule_16k 16384 "" $T KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=6.0 KVH_H_UNIFORM_BELOW=6144
  run g_u2536_16k 16384 "" $T KVH_H_Q=1.0 KVH_PCA_F=2.5362
  cp "$A" out/assets_merged.pt
elif [ "$MODE" = h2h ]; then
  T="KVH_H_MODE=tier"
  export KVH_H_DIAG=1
  echo "== 8k identity =="
  python kvhack/harness.py kvhack/solutions/identity.py --lengths 8192 --per-task 1 --skip 8 --revision $REV \
    --out out/ident_8k.jsonl > out/ident_8k.log 2>&1
  echo "IDENT8K rc=$? rows=$(wc -l < out/ident_8k.jsonl) $(date +%H:%M:%S)"
  run h_tier8k  8192 out/ident_8k.jsonl $T KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=6.0
  run h_tier16k 16384 "" $T KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=6.0 KVH_H_UNIFORM_BELOW=6144
  run h_tier4k  4096 "" $T KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=6.0 KVH_H_UNIFORM_BELOW=6144
  cp "$A" out/assets_merged.pt
elif [ "$MODE" = h2i ]; then
  T="KVH_H_MODE=tier"
  P="KVH_H_PROTECT=1"
  export KVH_H_DIAG=1
  echo "== canary 8 (16k/4k mix) =="
  run i_canary 16384,4096 "" $T $P KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=6.0 \
    KVH_H_UNIFORM_BELOW=6144 --tasks niah_single_3,niah_multikey_1,niah_multikey_2,cwe,vt,niah_multiquery
  run i_q25p_16k 16384 "" $T $P KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=6.0
  run i_q25p_4k  4096  "" $T $P KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=6.0
  run i_q33p_16k 16384 "" $T $P KVH_H_Q=0.33 KVH_H_RK_LO=64 KVH_H_RV_LO=32 KVH_H_F_LO=6.0
  run i_q25p_8k  8192  "" $T $P KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=6.0
  cp "$A" out/assets_merged.pt
elif [ "$MODE" = h2k ]; then
  T="KVH_H_MODE=tier"
  echo "== 8k identity =="
  python kvhack/harness.py kvhack/solutions/identity.py --lengths 8192 --per-task 1 --skip 8 --revision $REV \
    --out out/ident_8k.jsonl > out/ident_8k.log 2>&1
  echo "IDENT8K rc=$? rows=$(wc -l < out/ident_8k.jsonl) $(date +%H:%M:%S)"
  run k_q35_lo256_f45 8192 out/ident_8k.jsonl $T KVH_H_Q=0.35 KVH_H_RK_LO=256 KVH_H_RV_LO=128 KVH_H_F_LO=4.5
  run k_q35_lo512_f45 8192 out/ident_8k.jsonl $T KVH_H_Q=0.35 KVH_H_RK_LO=512 KVH_H_RV_LO=256 KVH_H_F_LO=4.5
  run k_q25_lo256_f45 8192 out/ident_8k.jsonl $T KVH_H_Q=0.25 KVH_H_RK_LO=256 KVH_H_RV_LO=128 KVH_H_F_LO=4.5
  run k_q35_lo256_f30 8192 out/ident_8k.jsonl $T KVH_H_Q=0.35 KVH_H_RK_LO=256 KVH_H_RV_LO=128 KVH_H_F_LO=3.0
  run k_q50_lo256_f45 8192 out/ident_8k.jsonl $T KVH_H_Q=0.50 KVH_H_RK_LO=256 KVH_H_RV_LO=128 KVH_H_F_LO=4.5
  run k_q25_lo512_f30 8192 out/ident_8k.jsonl $T KVH_H_Q=0.25 KVH_H_RK_LO=512 KVH_H_RV_LO=256 KVH_H_F_LO=3.0
  cp "$A" out/assets_merged.pt
elif [ "$MODE" = h2m ]; then
  T="KVH_H_MODE=tier"
  run m_q40_lo512_f30 16384 "" $T KVH_H_Q=0.40 KVH_H_RK_LO=512 KVH_H_RV_LO=256 KVH_H_F_LO=3.0
  run m_q50_lo512_f30 16384 "" $T KVH_H_Q=0.50 KVH_H_RK_LO=512 KVH_H_RV_LO=256 KVH_H_F_LO=3.0
  run m_q40_lo256_f45 16384 "" $T KVH_H_Q=0.40 KVH_H_RK_LO=256 KVH_H_RV_LO=128 KVH_H_F_LO=4.5
  run m_q50_lo256_f45 16384 "" $T KVH_H_Q=0.50 KVH_H_RK_LO=256 KVH_H_RV_LO=128 KVH_H_F_LO=4.5
  run m_q60_lo512_f30 16384 "" $T KVH_H_Q=0.60 KVH_H_RK_LO=512 KVH_H_RV_LO=256 KVH_H_F_LO=3.0
  run m_q60_lo256_f45 16384 "" $T KVH_H_Q=0.60 KVH_H_RK_LO=256 KVH_H_RV_LO=128 KVH_H_F_LO=4.5
elif [ "$MODE" = h2n ]; then
  T="KVH_H_MODE=tier"
  P="KVH_H_PROTECT=1"
  export KVH_H_DIAG=1
  run n_q25p_16k  16384 "" $T $P KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=6.0
  run n_q20p_16k  16384 "" $T $P KVH_H_Q=0.20 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=6.0
  run n_q25p_lo256_16k 16384 "" $T $P KVH_H_Q=0.25 KVH_H_RK_LO=256 KVH_H_RV_LO=128 KVH_H_F_LO=4.5
elif [ "$MODE" = h2p ]; then
  T="KVH_H_MODE=tier"
  # Benchmark 組長的假設：16k 全均勻、把 rank 砍掉（不是把 step 弄粗），能不能在 250x+ 保住 UUID 題
  run p_u_rk640_rv512_f22  16384 "" $T KVH_H_Q=1.0 KVH_PCA_RK=640 KVH_PCA_RV=512
  run p_u_rk768_rv640_f22  16384 "" $T KVH_H_Q=1.0 KVH_PCA_RK=768 KVH_PCA_RV=640
  run p_u_rk512_rv256_f15  16384 "" $T KVH_H_Q=1.0 KVH_PCA_RK=512 KVH_PCA_RV=256 KVH_PCA_F=1.5
elif [ "$MODE" = h2q ]; then
  T="KVH_H_MODE=tier"
  # S4's shape: full-rank tail, coarse step. The knee is between f8 and f10.
  run q_full_f85_16k 16384 "" $T KVH_H_Q=0.25 KVH_H_RK_LO=1280 KVH_H_RV_LO=1024 KVH_H_F_LO=8.5
  run q_full_f90_16k 16384 "" $T KVH_H_Q=0.25 KVH_H_RK_LO=1280 KVH_H_RV_LO=1024 KVH_H_F_LO=9.0
  run q_full_f80_16k 16384 "" $T KVH_H_Q=0.25 KVH_H_RK_LO=1280 KVH_H_RV_LO=1024 KVH_H_F_LO=8.0
else
  T="KVH_H_MODE=tier"
  run h2q25lo64_16k  16384 "" $T KVH_H_Q=0.25 KVH_H_RK_LO=64  KVH_H_RV_LO=32  KVH_H_F_LO=6.0
  run h2q25lo128_16k 16384 "" $T KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64  KVH_H_F_LO=6.0
  run h2q25lo256_16k 16384 "" $T KVH_H_Q=0.25 KVH_H_RK_LO=256 KVH_H_RV_LO=128 KVH_H_F_LO=6.0
  run h2q33lo128_16k 16384 "" $T KVH_H_Q=0.33 KVH_H_RK_LO=128 KVH_H_RV_LO=64  KVH_H_F_LO=6.0
  echo "== 4k identity =="
  python kvhack/harness.py kvhack/solutions/identity.py --lengths 4096 --per-task 1 --skip 8 --revision $REV \
    --out out/ident_4k.jsonl > out/ident_4k.log 2>&1
  echo "IDENT4K rc=$? rows=$(wc -l < out/ident_4k.jsonl) $(date +%H:%M:%S)"
  run h2q25lo128_4k 4096 out/ident_4k.jsonl $T KVH_H_Q=0.25 KVH_H_RK_LO=128 KVH_H_RV_LO=64 KVH_H_F_LO=6.0
  run h2q25lo64_4k  4096 out/ident_4k.jsonl $T KVH_H_Q=0.25 KVH_H_RK_LO=64  KVH_H_RV_LO=32 KVH_H_F_LO=6.0
fi

echo "== arms =="
python - <<'PY'
import glob, json, os
want = {"niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
        "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2"}
for f in sorted(glob.glob("out/h*.jsonl")):
    r = [json.loads(l) for l in open(f)]
    if not r:
        continue
    s = sum(x["score"] for x in r)
    ratio = sum(x["orig"] for x in r) / sum(x["nbytes"] for x in r)
    bpt = sum(x["nbytes"] for x in r) / sum(x["n"] for x in r)
    lost = [f"{x['task']} {x['score']:.2f}" for x in r if x["score"] < 0.999]
    print(f"{os.path.basename(f)[:-6]:16s} items {len(r):2d} score {s:5.2f} P {100 * s / 13:6.2f} ratio {ratio:7.2f} "
          f"B/token {bpt:6.0f} max_t {max(x['t_total'] for x in r):5.1f}s peak {max(x['peak_gb'] for x in r):5.1f}GB "
          f"losses {len(lost)}: {', '.join(lost)}")
PY
echo P1_${MODE}_DONE
