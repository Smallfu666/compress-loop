#!/bin/bash
# Run from the repository root in an existing H200 allocation with cached dev data.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 KVH_AGNOSTIC=1 KVH_MASKMODE=normal
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${KVH_STORE:?set KVH_STORE to the fitted asset directory}"
: "${KVH_DATA:?set KVH_DATA to the cached RULER dataset}"
KVH_STORE=$(cd "$KVH_STORE" && pwd)
KVH_DATA=$(cd "$KVH_DATA" && pwd)
export KVH_STORE KVH_DATA
if [[ -n ${SB_DATA2:-} ]]; then
    SB_DATA2=$(cd "$SB_DATA2" && pwd)
    export SB_DATA2
fi
for n in 4096 8192 16384; do
    [[ -s "$KVH_DATA/$n/test-00000-of-00001.parquet" ]] || { echo "Missing cached RULER $n" >&2; exit 1; }
done
for f in mrcr/mrcr-dev.jsonl bench2/bench2-dev.jsonl; do
    [[ -s "${SB_DATA2:-kvhack/data}/$f" ]] || { echo "Missing cached $f" >&2; exit 1; }
done

py=${KVH_PYTHON:-python}
# sbench starts its children with python from PATH.
export PATH="$("$py" -c 'import os, sys; print(os.path.dirname(sys.executable))'):$PATH"
weights=${KVH_PRED_WEIGHTS:-out/c24_weights.pt}
if [[ -z ${KVH_PRED_WEIGHTS:-} && ! -s "$weights" ]]; then
    weights=out/c25_weights.pt
fi
[[ -s "$weights" ]] || { echo "Set KVH_PRED_WEIGHTS to the c25 VK independent weights" >&2; exit 1; }
mkdir -p out
pk() {
    local name=$1
    shift
    "$py" kvhack/tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
        --unit head --fit all --out-dir "kvhack/out/$name" "$@" KVH_KEEP=0.2 KVH_STEP_K=1.6 KVH_STEP_V=1.5 \
        KVH_TAIL=128 KVH_TAILSTEP=0.5 KVH_SCORE=kvzap > "out/pack_$name.log"
}

# Build the two probe encoders once and reuse those exact files for sbench.
plain=c26_k16v15
integer=c26_k16v15_int
packed=c26_k16v15_int_pack2
pk "$plain" KVH_PRED=0 KVH_PACK2=0
pk "$integer" --pred "$weights" KVH_PRED=int KVH_PACK2=0
"$py" -u kvhack/tools/bytes_probe.py --plain "kvhack/out/$plain/compress.py" --integer "kvhack/out/$integer/compress.py" \
    --mrcr-dev "${SB_DATA2:-kvhack/data}/mrcr/mrcr-dev.jsonl" --revision b968826d9c46dd6066d109eabc6255188de91218 \
    --out out/c26_bytes.jsonl --notes kvhack/notes/loop_c26.md | tee out/c26_bytes.log
pk "$packed" --pred "$weights" --bytes-probe out/c26_bytes.jsonl KVH_PRED=int KVH_PACK2=1

export SB_SETS="mrcr r16 r8 r4"
export SB_CANDS="$plain=out/$plain $integer=out/$integer $packed=out/$packed"
export SB_PAR=${SB_PAR:-${SB_GPUS:-1}}
bash kvhack/tools/sbench.sh | tee out/c26_board.log

"$py" - <<'PY' | tee out/c26_gate.log
import json
import math
import os
import re
from fractions import Fraction
from pathlib import Path

from kvhack.tools.bytes_probe import record_table

out = Path("out")
arms = [pair.split("=")[0] for pair in os.environ["SB_CANDS"].split()]
sets = os.environ["SB_SETS"].split()
completed = {}
for shard, arm, rc, count in re.findall(r"^(\w+) (\w+) rc=(\d+) rows=(\d+)", (out / "c26_board.log").read_text(), re.M):
    key = (shard, arm)
    if int(rc) or key in completed:
        raise SystemExit(f"failed or repeated shard {key} rc={rc}")
    completed[key] = int(count)


def items(stem):
    with (out / f"{stem}.jsonl").open() as data:
        rows = list(map(json.loads, data))
    by_id = {r["id"]: r for r in rows}
    if not rows or len(rows) != len(by_id):
        raise SystemExit(f"{stem} empty or duplicate item IDs")
    return by_id


original = dict.fromkeys(arms, 0)
archived = dict.fromkeys(arms, 0)
timings = {}
passed = True
for shard in sets:
    base = items(f"base_{shard}")
    runs = {}
    for arm in arms:
        run = runs[arm] = items(f"{shard}_{arm}")
        if completed.get((shard, arm)) != len(run) or run.keys() != base.keys():
            raise SystemExit(f"{shard} {arm} incomplete run or different identities")
        for item, r in run.items():
            if any(r[k] != base[item][k] for k in ("item_hash", "protocol", "orig")):
                raise SystemExit(f"{shard} {arm} {item} mismatched item, protocol or original size")
            if r["orig"] <= 0 or r["nbytes"] <= 0:
                raise SystemExit(f"{shard} {arm} {item} invalid byte count")
            original[arm] += r["orig"]
            archived[arm] += r["nbytes"]
        if shard == "r16":
            times = [(r["t_compress"], r["t_decompress"]) for r in run.values()]
            if not all(math.isfinite(t) and t >= 0 for pair in times for t in pair):
                raise SystemExit(f"{arm} invalid r16 timing")
            with (out / f"r16_{arm}.jsonl.log").open() as log:
                summary, = [json.loads(line[8:]) for line in log if line.startswith("SUMMARY ")]
            gpu = summary["gpu"]
            both = max(sum(pair) for pair in times)
            timings[arm] = f"{both:.6f} s ({gpu})"
            print(f"{arm} r16 {gpu} max compress={max(c for c, d in times):.6f}s "
                  f"decompress={max(d for c, d in times):.6f}s max per-item sum={both:.6f}s")
            if arm == arms[2] and ("H200" not in gpu or both > 15):
                passed = False
    fields = ["pred", "score"]
    if shard == "mrcr":
        fields += ["difflib", "mrcr", "substring", "token_f1"]
    for arm in arms[1:]:
        differences = 0
        for item in sorted(base):
            for field in fields:
                if runs[arm][item][field] != runs[arms[0]][item][field]:
                    print(f"{shard} {item} {arm} differs from plain in {field}")
                    differences += 1
        print(f"{shard} {arm} compared {len(base)} items to plain, {differences} differing fields")
        passed &= differences == 0

for arm in arms:
    print(f"{arm} pooled ratio={original[arm] / archived[arm]:.6f}x ({original[arm]}/{archived[arm]} bytes)")
target = Fraction("64.46") * Fraction("1.002")
passed &= Fraction(original[arms[2]], archived[arms[2]]) > target
print("c26 submission gate", "PASS" if passed else "FAIL")
table = ["| Arm | Pooled original / archived bytes | Pooled ratio | Max 16k compress + decompress |",
         "|---|---:|---:|---:|"]
for arm in arms:
    table.append(f"| {arm} | {original[arm]:,} / {archived[arm]:,} | "
                 f"{original[arm] / archived[arm]:.6f} | {timings[arm]} |")
table.extend(["", f"Submission gate **{'PASS' if passed else 'FAIL'}**. See `out/c26_gate.log` for item comparisons."])
record_table(Path("kvhack/notes/loop_c26.md"), "benchmark", table)
raise SystemExit(0 if passed else 1)
PY
