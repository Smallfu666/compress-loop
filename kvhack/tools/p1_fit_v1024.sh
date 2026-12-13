#!/bin/bash
# p1 job: refit the same public-text basis with V stored to rank 1024 (K 1280), under a NEW filename so the frozen
# B3 assets (ed3f11a2...) are untouched. Then solve the step table at the B3 coded ranks.
set -uo pipefail
mkdir -p out
KEEP=/work/$USER/p1-pca145
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 KVH_AGNOSTIC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$KEEP"
NEW=$KEEP/assets_v1024.pt
[ -f "$NEW" ] && rm -f "$NEW"

echo "== fit (stored rk 1280 / rv 1024) =="
python kvhack/tools/p1_fit.py fit --assets "$NEW" --maxtok 8192 --rk 1280 --rv 1024 \
  --out "$KEEP/an_v1024.json" --min-free 22 > "$KEEP/fit_v1024.log" 2>&1
rc=$?
echo "FIT rc=$rc $(date +%H:%M:%S)"
tail -6 "$KEEP/fit_v1024.log"
[ "$rc" = 0 ] || { cp "$KEEP/fit_v1024.log" out/fit_v1024.log 2>/dev/null; echo FIT_FAILED; exit "$rc"; }

echo "== an (coded rk 1280 / rv 768, three rate points) =="
python kvhack/tools/p1_fit.py an --assets "$NEW" --maxtok 8192 --rk 1280 --rv 768 \
  --out "$KEEP/an_v1024.json" --targets 983,819,700 --min-free 12 > "$KEEP/an_v1024.log" 2>&1
rc=$?
echo "AN rc=$rc $(date +%H:%M:%S)"
grep -E "coded ranks|TARGET" "$KEEP/an_v1024.log" || tail -6 "$KEEP/an_v1024.log"

echo "== assets =="
python - "$NEW" <<'PY'
import hashlib, os, sys, torch
p = sys.argv[1]
a = torch.load(p, map_location="cpu", weights_only=True)
n = os.path.getsize(p)
u = sum(m["Uq"].numel() for m in a["mats"])
print("assets bytes", n, "MiB", round(n / 2**20, 2), "limit", 100 << 20, "ok", n <= (100 << 20))
print("basis values", u, "= 2x18432x(1280+1024)?", u == 2 * 18432 * 1280 + 2 * 18432 * 1024)
print("stored rk/rv", a["rk"], a["rv"], "steps", a.get("steps"), "step_ranks", a.get("step_ranks"))
print("tokens", a["tokens"], "docs", len(a["docs"]), "sources", a["sources"])
for i, m in enumerate(a["mats"]):
    print("mat", i, tuple(m["Uq"].shape), str(m["Uq"].dtype))
print("sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())
print("no text keys:", [k for k in a if k in ("text", "context", "question", "answer", "prompt")] == [])
PY
cp "$NEW" out/assets_v1024.pt
cp "$KEEP/an_v1024.json" out/an_v1024.json 2>/dev/null
cp "$KEEP/fit_v1024.log" out/fit_v1024.log 2>/dev/null
cp "$KEEP/an_v1024.log" out/an_v1024.log 2>/dev/null
sha256sum "$NEW" | cut -d' ' -f1 > "$KEEP/assets_v1024.sha256"
echo "old assets untouched:"; sha256sum "$KEEP/assets.pt"
echo P1_V1024_DONE
