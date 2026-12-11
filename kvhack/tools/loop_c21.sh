#!/bin/bash
# From the repo root in an H200 allocation with the screen datasets and KVH_STORE available.
set -euo pipefail
cd kvhack
mkdir -p out
cands=()
pk() {
  local name=$1 score=$2 keep=$3
  python tools/pack_v10.py --klt "${KVH_STORE:?set KVH_STORE}/klt_v1.pt" \
    --kvzap "$KVH_STORE/assets_kvzap.pt" --unit head --fit all --out-dir "out/$name" \
    "KVH_SCORE=$score" "KVH_KEEP=$keep" KVH_STEP_K=1.6 KVH_STEP_V=1.5 > "out/pack_$name.log" 2>&1
  cands+=("$name=out/$name")
}
pk c21_kvzap20 kvzap 0.20
pk c21_kvzap15 kvzap 0.15
pk c21_kvzip20 kvzip 0.20
pk c21_kvzip15 kvzip 0.15
pk c21_kvzipplus15 kvzip+ 0.15
cd ..

export SB_SETS="mrcr mval r16 r8 r4" SB_CANDS="${cands[*]}"
mkdir -p out
# Screen at two processes per GPU, then time the replay arms at 16k again one process at a time: the timing gate
# needs an idle GPU, and the rerun rewrites the same r16 files (same scores, idle-GPU t_compress).
SB_PAR=$((2 * ${SB_GPUS:-1})) bash kvhack/tools/sbench.sh | tee out/c21_screen.log
SB_SETS=r16 SB_CANDS="c21_kvzip20=out/c21_kvzip20 c21_kvzip15=out/c21_kvzip15 c21_kvzipplus15=out/c21_kvzipplus15" \
  SB_PAR=1 bash kvhack/tools/sbench.sh | tee -a out/c21_screen.log
if grep -Eq ' rc=[1-9][0-9]* rows=' out/c21_screen.log; then
  echo "Incomplete c21 screen. See shard return codes in out/c21_screen.log." >&2
  exit 1
fi

python - <<'PY' | tee -a out/c21_screen.log
import json
import math
import os
from pathlib import Path

out = Path("out")
names = [entry.split("=")[0] for entry in os.environ["SB_CANDS"].split()]
totals = {name: [0.0, 0.0] for name in ["base", *names]}
worst = {}
for shard in os.environ["SB_SETS"].split():
    ruler = shard.startswith("r")
    group, metric, expected = (0, "score", 26) if ruler else (1, "difflib", 24)
    identity = None
    for name in totals:
        path = out / (f"base_{shard}.jsonl" if name == "base" else f"{shard}_{name}.jsonl")
        with path.open() as f:
            rows = list(map(json.loads, f))
        items = {r["id"]: (r["item_hash"], r["protocol"]) for r in rows}
        if len(items) != expected or len(rows) != expected or (identity is not None and items != identity):
            raise SystemExit(f"Incomplete or unmatched screen in {path}")
        identity = items
        totals[name][group] += sum(r[metric] for r in rows)
        if shard == "r16" and name.startswith("c21_kvzip"):
            times = [r["t_compress"] for r in rows]
            if not all(math.isfinite(t) and t > 0 for t in times):
                raise SystemExit(f"Invalid t_compress in {path}")
            for r in rows:
                print(f'{name} {r["id"]} n={r["n"]} t_compress={r["t_compress"]}s')
            with Path(f"{path}.log").open() as log:
                gpu = next((json.loads(line[8:])["gpu"] for line in log if line.startswith("SUMMARY ")), "")
            if "H200" not in gpu.upper():
                raise SystemExit(f"{path}: timing gate requires H200, harness reported {gpu!r}")
            worst[name] = max(times)

p = {name: [100 * s / b for s, b in zip(scores, totals["base"])] for name, scores in totals.items()}
control = p["c21_kvzap20"]
for name in ("c21_kvzip15", "c21_kvzipplus15"):
    ruler, mrcr = p[name]
    passes = ruler >= control[0] - 1 and mrcr >= control[1] - 2 and worst[name] <= 12
    print(f"{name} RULER dev2={ruler:.3f} MRCR-48={mrcr:.3f} max t_compress={worst[name]:.4f}s "
          f"meets H200 screen thresholds={passes}")
PY
