#!/bin/bash
# p1 job: fit the parent assets on public text (K stored to rank 1280, V to 768), solve the step for three rate points
# on held-out documents and keep the table in the assets, freeze compress.py, then run the judge path on it.
set -uo pipefail
mkdir -p out
KEEP=/work/$USER/p1-pca145
REV=b968826d9c46dd6066d109eabc6255188de91218
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$KEEP"

echo "== fit (stored rk 1280 / rv 768) =="
python kvhack/tools/p1_fit.py fit --assets "$KEEP/assets.pt" --maxtok 8192 --rk 1280 --rv 768 \
  --out "$KEEP/an.json" --min-free 22 > "$KEEP/fit.log" 2>&1
rc=$?
echo "FIT rc=$rc $(date +%H:%M:%S)"
tail -8 "$KEEP/fit.log"
[ "$rc" = 0 ] || { cp "$KEEP/fit.log" out/fit.log 2>/dev/null; echo FIT_FAILED; exit "$rc"; }

echo "== an (coded rk 1024 / rv 512, three rate points) =="
python kvhack/tools/p1_fit.py an --assets "$KEEP/assets.pt" --maxtok 8192 --rk 1024 --rv 512 \
  --out "$KEEP/an.json" --targets 983,819,700 --min-free 12 > "$KEEP/an.log" 2>&1
rc=$?
echo "AN rc=$rc $(date +%H:%M:%S)"
grep -E "coded ranks|TARGET" "$KEEP/an.log" || tail -6 "$KEEP/an.log"

echo "== assets =="
python - "$KEEP/assets.pt" <<'PY'
import hashlib, os, sys, torch
p = sys.argv[1]
a = torch.load(p, map_location="cpu", weights_only=True)
n = os.path.getsize(p)
print("assets bytes", n, "MiB", round(n / 2**20, 2), "limit", 100 << 20, "ok", n <= (100 << 20))
print("stored rk/rv", a["rk"], a["rv"], "steps", a.get("steps"), "step_ranks", a.get("step_ranks"))
print("tokens", a["tokens"], "sources", a["sources"], "docs", len(a["docs"]))
for i, m in enumerate(a["mats"]):
    print("mat", i, "Uq", tuple(m["Uq"].shape), str(m["Uq"].dtype), "off", tuple(m["off"].shape))
print("sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())
print("no text keys:", [k for k in a if k in ("text", "context", "question", "answer", "prompt")] == [])
PY
cp "$KEEP/assets.pt" out/assets.pt
cp "$KEEP/an.json" out/an.json 2>/dev/null
cp "$KEEP/an.log" out/an.log 2>/dev/null
cp "$KEEP/fit.log" out/fit.log 2>/dev/null
sha256sum "$KEEP/assets.pt" | cut -d' ' -f1 > "$KEEP/assets.sha256"

echo "== pack (default TARGET 983) =="
python kvhack/tools/p1_pack.py --assets "$KEEP/assets.pt" --out-dir out/p1_pca145 --target 983 || { echo PACK_FAILED; exit 1; }

echo "== ruler data =="
python - <<'PY'
import glob, os
hub = os.environ["HF_HOME"] + "/hub"
root = sorted(glob.glob(os.path.join(hub, "datasets--simonjegou--ruler", "snapshots", "*")))
data = "/work/%s/p1-pca145/ruler" % os.environ["USER"]
for L in (4096, 8192, 16384):
    hits = glob.glob(os.path.join(root[0], "**", str(L), "*.parquet"), recursive=True) if root else []
    if not hits:
        raise SystemExit(f"no parquet for {L}")
    os.makedirs(os.path.join(data, str(L)), exist_ok=True)
    dst = os.path.join(data, str(L), "test-00000-of-00001.parquet")
    if not os.path.exists(dst):
        os.symlink(hits[0], dst)
    print(L, "rows", len(__import__("pyarrow.parquet", fromlist=["x"]).read_table(dst).to_pylist()))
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
echo P1_ALL_DONE
