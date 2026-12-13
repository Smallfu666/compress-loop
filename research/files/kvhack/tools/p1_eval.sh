#!/bin/bash
# p1 job: freeze the candidate, then run the judge path on it -- 4k/8k/16k roundtrip and RULER 16k, 13 tasks, one item
# each, paired against identity.
set -uo pipefail
mkdir -p out
KEEP=/work/$USER/p1-pca145
REV=b968826d9c46dd6066d109eabc6255188de91218
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "== assets =="
ls -l "$KEEP/assets.pt" || { echo NO_ASSETS; exit 1; }
sha256sum "$KEEP/assets.pt"
F=$(python -c "import json;print(round(json.load(open('$KEEP/an.json'))['targets']['983']['f'],6))")
echo "step f=$F"
grep -E "TARGET|trunc rel" "$KEEP/an.log" | tail -8

echo "== gpu =="
python -c 'import torch,sys;f,t=torch.cuda.mem_get_info();print("gpu free %.1f of %.1f GiB"%(f/2**30,t/2**30));sys.exit(3 if f < 24*2**30 else 0)' || { echo GATE_GPU_BUSY; exit 3; }

echo "== pack =="
python kvhack/tools/p1_pack.py --assets "$KEEP/assets.pt" --out-dir out/p1_pca145 \
  KVH_PCA_RK=1024 KVH_PCA_RV=512 "KVH_PCA_F=$F" || { echo PACK_FAILED; exit 1; }
cp "$KEEP/an.json" out/p1_pca145/an.json 2>/dev/null

echo "== ruler data =="
python - <<'PY'
import glob, os, shutil
hub = os.environ["HF_HOME"] + "/hub"
root = sorted(glob.glob(os.path.join(hub, "datasets--simonjegou--ruler", "snapshots", "*")))
print("snapshots", root)
data = "/work/%s/p1-pca145/ruler" % os.environ["USER"]
for L in (4096, 8192, 16384):
    hits = glob.glob(os.path.join(root[0], "**", str(L), "*.parquet"), recursive=True) if root else []
    print(L, hits[:3])
    if not hits:
        raise SystemExit(f"no parquet for {L}")
    os.makedirs(os.path.join(data, str(L)), exist_ok=True)
    dst = os.path.join(data, str(L), "test-00000-of-00001.parquet")
    if not os.path.exists(dst):
        os.symlink(hits[0], dst)
    import pyarrow.parquet as pq
    t = pq.read_table(dst).to_pylist()
    print(L, "rows", len(t), "tasks", len({r["task"] for r in t}), "keys", sorted(t[0])[:8])
PY
[ $? = 0 ] || { echo NO_RULER_DATA; exit 1; }
export KVH_DATA=/work/$USER/p1-pca145/ruler

echo "== roundtrip 4k/8k/16k (identity) =="
python kvhack/harness.py kvhack/solutions/identity.py --lengths 4096,8192,16384 --per-task 1 --skip 8 \
  --tasks niah_single_1 --revision $REV --out out/ident_rt.jsonl 2>&1 | tail -5
echo "== roundtrip 4k/8k/16k (candidate) =="
python kvhack/harness.py out/p1_pca145/compress.py --lengths 4096,8192,16384 --per-task 1 --skip 8 \
  --tasks niah_single_1 --revision $REV --baseline out/ident_rt.jsonl --out out/cand_rt.jsonl 2>&1 | tail -6

echo "== RULER 16k, 13 tasks (identity) =="
python kvhack/harness.py kvhack/solutions/identity.py --lengths 16384 --per-task 1 --skip 8 \
  --revision $REV --out out/ident_16k.jsonl 2>&1 | tail -3
echo "== RULER 16k, 13 tasks (candidate) =="
python kvhack/harness.py out/p1_pca145/compress.py --lengths 16384 --per-task 1 --skip 8 \
  --revision $REV --baseline out/ident_16k.jsonl --out out/cand_16k.jsonl 2>&1 | tail -16

echo "== paired verdict =="
python - <<'PY'
import json
def rows(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(p)}
for name in ("rt", "16k"):
    b, c = rows(f"out/ident_{name}.jsonl"), rows(f"out/cand_{name}.jsonl")
    ids = sorted(set(b) & set(c))
    if not ids:
        print(name, "no paired rows"); continue
    sb = sum(b[i]["score"] for i in ids); sc = sum(c[i]["score"] for i in ids)
    win = sum(1 for i in ids if c[i]["score"] > b[i]["score"] + 1e-9)
    loss = sum(1 for i in ids if c[i]["score"] < b[i]["score"] - 0.25)
    ratio = sum(c[i]["orig"] for i in ids) / sum(c[i]["nbytes"] for i in ids)
    print(f"{name}: items {len(ids)} identity {sb:.2f} candidate {sc:.2f} P {100 * sc / sb if sb else float('nan'):.2f} "
          f"wins {win} losses {loss} ratio {ratio:.2f} "
          f"max_t {max(c[i]['t_total'] for i in ids):.1f}s max_compress {max(c[i]['t_compress'] for i in ids):.1f}s "
          f"max_decompress {max(c[i]['t_decompress'] for i in ids):.1f}s peak_gb {max(c[i]['peak_gb'] for i in ids):.1f}")
    for i in ids:
        print(f"  {i:26s} n={c[i]['n']:6d} ratio={c[i]['orig'] / c[i]['nbytes']:7.2f} bytes={c[i]['nbytes']:8d} "
              f"score {b[i]['score']:.2f}->{c[i]['score']:.2f} t={c[i]['t_total']:.1f}s "
              f"(c {c[i]['t_compress']:.1f} d {c[i]['t_decompress']:.1f})")
PY
echo EVAL_ALL_DONE
