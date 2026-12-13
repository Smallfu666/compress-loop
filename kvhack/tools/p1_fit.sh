#!/bin/bash
# p1 job: fit the key-heavy all-position PCA basis on public text, solve the step for 983 B/token, leave the assets on
# /work for the eval job and in out/ so they come back.
set -uo pipefail
mkdir -p out
KEEP=/work/$USER/p1-pca145
mkdir -p "$KEEP"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "== inventory =="
python - <<'PY'
import glob, os
hub = os.environ.get("HF_HOME", "/work") + "/hub"
for pat in ("datasets--simonjegou--ruler", "datasets--Salesforce--wikitext", "datasets--HuggingFaceFW--fineweb-edu",
            "datasets--HuggingFaceH4--ultrachat_200k", "models--Qwen--Qwen3-8B"):
    d = os.path.join(hub, pat)
    hits = sorted(glob.glob(os.path.join(d, "snapshots", "*", "**", "*.parquet"), recursive=True))
    print(pat, "->", len(hits), "parquet", [os.path.relpath(h, d) for h in hits][:12])
PY

echo "== fit =="
python kvhack/tools/p1_fit.py fit --assets "$KEEP/assets.pt" --maxtok 8192 --rk 1024 --rv 512 \
  --out "$KEEP/an.json" --min-free 22 > "$KEEP/fit.log" 2>&1
rc=$?
echo "FIT rc=$rc $(date +%H:%M:%S)"
tail -6 "$KEEP/fit.log"
[ "$rc" = 0 ] || { cp "$KEEP/fit.log" out/fit.log 2>/dev/null; echo FIT_FAILED; exit "$rc"; }

echo "== an =="
python kvhack/tools/p1_fit.py an --assets "$KEEP/assets.pt" --maxtok 8192 --rk 1024 --rv 512 \
  --out "$KEEP/an.json" --targets 983 --min-free 12 > "$KEEP/an.log" 2>&1
rc=$?
echo "AN rc=$rc $(date +%H:%M:%S)"
tail -12 "$KEEP/an.log"

echo "== assets =="
python - "$KEEP/assets.pt" <<'PY'
import hashlib, os, sys, torch
p = sys.argv[1]
a = torch.load(p, map_location="cpu", weights_only=True)
n = os.path.getsize(p)
print("assets bytes", n, "MiB", round(n / 2**20, 2), "limit", 100 << 20, "ok", n <= (100 << 20))
print("rk rv", a["rk"], a["rv"], "blocks", a["blocks"], "skip", a["skip"], "tokens", a["tokens"])
for i, m in enumerate(a["mats"]):
    print("mat", i, "Uq", tuple(m["Uq"].shape), m["Uq"].dtype, "off", tuple(m["off"].shape))
print("sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())
print("has no text keys:", [k for k in a if k in ("text", "context", "question", "answer")] == [])
PY
cp "$KEEP/assets.pt" out/assets.pt
cp "$KEEP/an.json" out/an.json 2>/dev/null
cp "$KEEP/fit.log" out/fit.log 2>/dev/null
cp "$KEEP/an.log" out/an.log 2>/dev/null
sha256sum "$KEEP/assets.pt" | cut -d' ' -f1 > "$KEEP/assets.sha256"
echo FIT_ALL_DONE
