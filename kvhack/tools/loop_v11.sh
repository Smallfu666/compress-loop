#!/bin/bash
# Run in an existing H200 allocation. --report only reads a completed results directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
export SB_SETS="lb lbv r16 s16 t16 r8 mrcr"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export KVH_AGNOSTIC=1 KVH_MASKMODE=normal PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${KVH_PYTHON:-python}

report() {
    "$py" - "$1" <<'PY'
import math
import os
from pathlib import Path
import sys

from kvhack.tools.compare import index_rows, load_rows, match_rows

directory = Path(sys.argv[1])
shards = os.environ["SB_SETS"].split()
arms = ("c663", "lift90", "lift110", "lift130")
longbench = ("lb", "lbv")
ruler = ("r16", "s16", "t16", "r8")
sizes = dict(lb=39, lbv=39, r16=26, s16=26, t16=39, r8=26, mrcr=24)
protocol = "agnostic:mask=normal:model=Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218"


def contest_score(row, shard):
    if "score" in row:
        score = float(row["score"])
    elif shard not in ruler and row["answer"] and all(row["answer"]):
        score = float(any(ref.lower() in row["pred"].lower() for ref in row["answer"]))
    else:
        raise ValueError(f"missing score on {shard} {row['id']}")
    if not 0 <= score <= 1:
        raise ValueError(f"invalid score on {shard} {row['id']}")
    return score


def load_panel():
    panel = {}
    seen = set()
    for shard in shards:
        base_rows = load_rows(directory / f"base_{shard}.jsonl")
        base = index_rows(base_rows)
        if len(base) != sizes[shard] or any(row["protocol"] != protocol for row in base_rows):
            raise ValueError(f"{shard}: expected {sizes[shard]} agnostic identity items at the pinned revision")
        if seen.intersection(base):
            raise ValueError(f"{shard}: overlapping shard IDs")
        seen.update(base)
        panel[shard] = dict(identity=base)
        for arm in arms:
            rows = load_rows(directory / f"{shard}_{arm}.jsonl")
            _, run = match_rows(base_rows, rows)
            panel[shard][arm] = run
        for arm, run in panel[shard].items():
            for item, row in run.items():
                if any(row[key] != base[item][key] for key in ("orig", "n")):
                    raise ValueError(f"{shard} {arm} {item}: changed cache size")
                if any(type(row[key]) is not int or row[key] <= 0 for key in ("orig", "nbytes", "n")):
                    raise ValueError(f"{shard} {arm} {item}: invalid size")
                if any(not math.isfinite(row[key]) or row[key] < 0 for key in ("t_compress", "t_decompress")):
                    raise ValueError(f"{shard} {arm} {item}: invalid timing")
                row["hit"] = contest_score(row, shard)
    return panel


panel = load_panel()


def compare(arm, group, label):
    pairs = [(panel[shard]["identity"][item]["hit"], panel[shard]["c663"][item]["hit"], row["hit"])
             for shard in group for item, row in panel[shard][arm].items()]
    identity, control, current = zip(*pairs)
    base, score = math.fsum(identity), math.fsum(current)
    perf = f"{100 * score / base:.2f}" if base else "n/a"
    solved, reference, hits = [{index for index, value in enumerate(series) if value == 1}
                               for series in (identity, control, current)]
    lost = len(solved & (reference - hits))
    gained = len(solved & (hits - reference))
    print(f"{arm} {label} n={len(pairs)} score={score:.4f}/{base:.4f} P={perf} "
          f"vs_id=-{len(solved - hits)}/+{len(hits - solved)} "
          f"vs_663=-{len(reference - hits)}/+{len(hits - reference)} "
          f"id_solved_vs_663=-{lost}/+{gained} net_loss={lost - gained}")
    if label in ("LongBench", "RULER") and not solved.intersection(reference):
        raise ValueError(f"{label}: no identity-solved control hits to compare")
    return lost - gained


for arm in arms:
    for shard in shards:
        compare(arm, (shard,), shard)
    lb_loss = compare(arm, longbench, "LongBench")
    ruler_loss = compare(arm, ruler, "RULER")
    all_rows = [row for shard in shards for row in panel[shard][arm].values()]
    ratio = sum(row["orig"] for row in all_rows) / sum(row["nbytes"] for row in all_rows)
    times = [(row["t_compress"], row["t_decompress"]) for shard in shards
             for row in panel[shard][arm].values() if shard in ("r16", "s16", "t16") or row["n"] >= 16384]
    paired = max(sum(pair) for pair in times)
    passed = lb_loss <= 1 and ruler_loss <= 1 and ratio >= 85 and paired <= 15
    gate = "control" if arm == "c663" else ("PASS" if passed else "FAIL")
    print(f"{arm} pooled n={len(all_rows)} ratio={ratio:.5f}x "
          f"max16k_compress={max(pair[0] for pair in times):.4f}s "
          f"max16k_decompress={max(pair[1] for pair in times):.4f}s max16k_pair={paired:.4f}s "
          f"lb_net={lb_loss} ruler_net={ruler_loss} gate={gate}")
PY
}

if [[ $# -eq 2 && $1 == --report ]]; then
    report "$2"
    exit 0
fi
[[ $# -eq 0 ]] || { echo "usage: bash kvhack/tools/loop_v11.sh [--report RESULTS_DIR]" >&2; exit 2; }
: "${KVH_STORE:?set KVH_STORE to the fitted asset cache}"
: "${KVH_DATA:?set KVH_DATA to the cached RULER directory}"
KVH_STORE=$(cd "$KVH_STORE" && pwd)
KVH_DATA=$(cd "$KVH_DATA" && pwd)
data2=$(cd "${SB_DATA2:-kvhack/data}" && pwd)
export KVH_STORE KVH_DATA
unset SB_DATA2
for length in 4096 8192 16384; do
    [[ -s $KVH_DATA/$length/test-00000-of-00001.parquet ]] || { echo "Missing RULER $length" >&2; exit 2; }
done
for file in bench2/bench2-dev.jsonl bench2/bench2-validation.jsonl mrcr/mrcr-dev.jsonl; do
    [[ -s $data2/$file ]] || { echo "Missing cached $file" >&2; exit 2; }
done
py_dir=$("$py" -c 'import os, sys; print(os.path.dirname(sys.executable))')
export PATH="$py_dir:$PATH"
export SB_GPUS=${SB_GPUS:-1} SB_PAR=1
python - <<'PY'
import os, torch
count = int(os.environ["SB_GPUS"])
if not 0 < count <= torch.cuda.device_count() or any("H200" not in torch.cuda.get_device_name(index)
                                                      for index in range(count)):
    raise SystemExit("The 15 s gate requires an allocated H200")
PY

# Isolate sbench's fixed output names so a failed arm cannot reuse an older JSONL.
mkdir -p kvhack/out out
work=$(mktemp -d "$PWD/kvhack/out/v11.XXXXXX")
results="$PWD/out/${work##*/}"
mkdir "$work/kvhack" "$results"
ln -s "$PWD/kvhack/harness.py" "$PWD/kvhack/solutions" "$PWD/kvhack/tools" "$work/kvhack/"
ln -s "$data2" "$work/kvhack/data"
ln -s "$results" "$work/out"
echo "v11 results: $results"
common=(--klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" --unit head --fit all)
export SB_CANDS="c663=c663 lift90=lift90 lift110=lift110 lift130=lift130"
(
    cd "$work/kvhack"
    python tools/pack_v10.py "${common[@]}" --out-dir c663 KVH_KEEP=0.2 KVH_STEP_K=1.6 KVH_STEP_V=1.5 \
        KVH_SCORE=kvzap KVH_PRED=0 KVH_TAIL=128 KVH_TAILSTEP=0.5
    for point in 90 110 130; do
        python tools/pack_v11.py "${common[@]}" --out-dir "lift$point" KVH_LIFT="$point" KVH_FINE=0.2
    done
) | tee "$results/pack.log"
(cd "$work" && bash kvhack/tools/sbench.sh) > "$results/sbench.log" 2>&1 || {
    tail -30 "$results/sbench.log" >&2
    exit 1
}
report "$results" | tee "$results/contest.log"
