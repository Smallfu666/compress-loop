#!/bin/bash
# From the repository root in an existing allocation with the model, WikiText and board data cached.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 KVH_TAIL=128
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${KVH_STORE:?set KVH_STORE to the fitted asset directory}"
KVH_STORE=$(cd "$KVH_STORE" && pwd)
export KVH_STORE
py=${KVH_PYTHON:-python}
assets=(--klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt")
mkdir -p out kvhack/out

"$py" -u kvhack/tools/dpcm_probe.py --joint "${assets[@]}" --out out/c24_probe.json | tee out/c24_probe.log
decision=$("$py" - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("out/c24_probe.json").read_text())
winner = report["pooled"]["qualifying_pair"]
if winner is None:
    print("stop")
else:
    name = winner["K"]
    assert report["joint"] and report["build"] and winner["qualifies"] and winner["V"] == name
    order, mode = name.split("_")
    print(order, mode, report["predictor_sha256"][name])
PY
)
if [[ $decision == stop ]]; then
    echo "c24 stopped at the coefficient gate. See out/c24_probe.json."
    exit 0
fi
read -r order mode digest <<< "$decision"
weights=out/c24_weights.pt
"$py" -u kvhack/tools/fit_pred.py "${assets[@]}" --order "$order" --layers "$mode" \
    --expect-sha256 "$digest" --out "$weights" | tee out/c24_fit.log

pk() {
    local name=$1
    shift
    "$py" kvhack/tools/pack_v10.py "${assets[@]}" --unit head --fit all --out-dir "kvhack/out/$name" \
        "$@" KVH_SCORE=kvzap KVH_KEEP=0.2 KVH_STEP_K=1.6 KVH_STEP_V=1.5 > "out/pack_$name.log"
}
pk c24_k16v15
pred=(--pred "$weights")
if [[ $mode == previous ]]; then
    pred+=(--pred-previous-layer)
fi
pk c24_k16v15_pred "${pred[@]}"

: "${KVH_DATA:?set KVH_DATA to the cached RULER dataset}"
KVH_DATA=$(cd "$KVH_DATA" && pwd)
export KVH_DATA
if [[ -n ${SB_DATA2:-} ]]; then
    SB_DATA2=$(cd "$SB_DATA2" && pwd)
    export SB_DATA2
fi
data2=${SB_DATA2:-kvhack/data}
for file in bench2/bench2-dev.jsonl mrcr/mrcr-dev.jsonl mrcr/mrcr-validation.jsonl mrcr/mrcr-test.jsonl; do
    [[ -s "$data2/$file" ]] || { echo "Missing cached board data: $file" >&2; exit 1; }
done
export SB_SETS="mrcr mval mtest r16 s16 t16 r8 s8 t8 r4 s4 t4 lb"
export SB_CANDS="c24_k16v15=out/c24_k16v15 c24_k16v15_pred=out/c24_k16v15_pred"
bash kvhack/tools/sbench.sh | tee out/c24_board.log
if grep -Eq ' rc=[1-9][0-9]* rows=' out/c24_board.log; then
    echo "A c24 board shard failed. See out/c24_board.log." >&2
    exit 1
fi
"$py" - <<'PY'
import json
import os
from pathlib import Path

out = Path("out")
for shard in os.environ["SB_SETS"].split():
    paired = None
    for stem in [f"base_{shard}", f"{shard}_c24_k16v15", f"{shard}_c24_k16v15_pred"]:
        with (out / f"{stem}.jsonl").open() as stream:
            rows = list(map(json.loads, stream))
        items = {r["id"]: (r["item_hash"], r["protocol"]) for r in rows}
        if not items or len(items) != len(rows) or (paired is not None and items != paired):
            raise SystemExit(f"Unmatched or incomplete board shard {stem}")
        paired = items
        if shard == "r16":
            print(stem, {k: max(r[k] for r in rows) for k in ("t_compress", "t_decompress", "t_total")})
PY
