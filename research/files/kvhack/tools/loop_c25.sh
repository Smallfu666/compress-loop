#!/bin/bash
# Run from the repository root in an existing allocation with cached assets and data.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 KVH_TAIL=128
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${KVH_STORE:?set KVH_STORE to the fitted asset directory}"
: "${KVH_DATA:?set KVH_DATA to the cached RULER dataset}"
KVH_STORE=$(cd "$KVH_STORE" && pwd)
KVH_DATA=$(cd "$KVH_DATA" && pwd)
export KVH_STORE KVH_DATA
if [[ -n ${SB_DATA2:-} ]]; then
    SB_DATA2=$(cd "$SB_DATA2" && pwd)
    export SB_DATA2
fi
for file in bench2/bench2-dev.jsonl mrcr/mrcr-dev.jsonl; do
    [[ -s "${SB_DATA2:-kvhack/data}/$file" ]] || { echo "Missing cached $file" >&2; exit 1; }
done

py=${KVH_PYTHON:-python}
assets=(--klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt")
mkdir -p out
weights=${KVH_PRED_WEIGHTS:-out/c24_weights.pt}
if [[ -z ${KVH_PRED_WEIGHTS:-} && ! -s "$weights" ]]; then
    weights=out/c25_weights.pt
    "$py" -u kvhack/tools/fit_pred.py "${assets[@]}" --order VK --layers independent --out "$weights" \
        | tee out/c25_fit.log
fi
pk() {
    local name=$1
    shift
    "$py" kvhack/tools/pack_v10.py "${assets[@]}" --unit head --fit all --out-dir "kvhack/out/$name" \
        "$@" KVH_KEEP=0.2 KVH_STEP_K=1.6 KVH_STEP_V=1.5 > "out/pack_$name.log"
}
pk c25_k16v15 KVH_PRED=0
pk c25_k16v15_int --pred "$weights" KVH_PRED=int

export SB_SETS="mrcr r16 r8 r4"
export SB_CANDS="c25_k16v15=out/c25_k16v15 c25_k16v15_int=out/c25_k16v15_int"
export SB_PAR=${SB_PAR:-${SB_GPUS:-1}}
bash kvhack/tools/sbench.sh | tee out/c25_board.log
if grep -Eq ' rc=[1-9][0-9]* rows=' out/c25_board.log; then
    echo "A c25 shard failed. See out/c25_board.log." >&2
    exit 1
fi
"$py" - <<'PY'
import json
import os
from pathlib import Path

out = Path("out")
arms = ("c25_k16v15", "c25_k16v15_int")


def items(stem):
    with (out / f"{stem}.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    by_id = {r["id"]: r for r in rows}
    if not rows or len(by_id) != len(rows):
        raise SystemExit(f"{stem} is empty or contains duplicate IDs")
    return by_id


passed = True
original = [0, 0]
archived = [0, 0]
for shard in os.environ["SB_SETS"].split():
    base = items(f"base_{shard}")
    runs = [items(f"{shard}_{arm}") for arm in arms]
    for i, run in enumerate(runs):
        if run.keys() != base.keys():
            print(shard, arms[i], "missing", sorted(base.keys() - run.keys()), "extra", sorted(run.keys() - base.keys()))
            passed = False
        for item in base.keys() & run.keys():
            for field in ("item_hash", "protocol", "orig"):
                if run[item][field] != base[item][field]:
                    print(shard, item, arms[i], field, "differs from identity")
                    passed = False
        original[i] += sum(r["orig"] for r in run.values())
        archived[i] += sum(r["nbytes"] for r in run.values())
        if shard == "r16":
            tc = max(r["t_compress"] for r in run.values())
            td = max(r["t_decompress"] for r in run.values())
            both = max(r["t_compress"] + r["t_decompress"] for r in run.values())
            with (out / f"{shard}_{arms[i]}.jsonl.log").open() as log:
                summary, = [json.loads(line[8:]) for line in log if line.startswith("SUMMARY ")]
            gpu = summary["gpu"]
            print(f"{arms[i]} r16 {gpu} max t_compress={tc:.6f}s t_decompress={td:.6f}s sum_per_item={both:.6f}s")
            if i == 1 and ("H200" not in gpu or not both < 15):
                passed = False
    fields = ("score", "pred", "difflib") if shard == "mrcr" else ("score", "pred")
    for item in sorted(runs[0].keys() & runs[1].keys()):
        for field in fields:
            a, b = (run[item][field] for run in runs)
            if a != b:
                print(f"{shard} {item} {field} plain={a!r} int={b!r}")
                passed = False

for arm, size, coded in zip(arms, original, archived):
    print(f"{arm} pooled ratio={size / coded:.6f}x ({size}/{coded} bytes)")
if original[1] * archived[0] <= original[0] * archived[1]:
    passed = False
print("c25 gate", "PASS" if passed else "FAIL")
raise SystemExit(0 if passed else 1)
PY
