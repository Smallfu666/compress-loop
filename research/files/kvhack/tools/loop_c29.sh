#!/bin/bash
# Run from the repo root in an existing H200 allocation with cached WikiText and dev sets.
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export KVH_AGNOSTIC=1 KVH_MASKMODE=normal KVH_TAIL=128
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${KVH_STORE:?set KVH_STORE to the fitted assets directory}"
: "${KVH_DATA:?set KVH_DATA to the cached RULER dataset}"
KVH_STORE=$(cd "$KVH_STORE" && pwd)
KVH_DATA=$(cd "$KVH_DATA" && pwd)
export KVH_STORE KVH_DATA
for n in 4096 8192 16384; do
    [[ -s "$KVH_DATA/$n/test-00000-of-00001.parquet" ]] || { echo "Missing cached RULER $n" >&2; exit 1; }
done
# sbench checks for both files before launching the requested sets.
for f in mrcr/mrcr-dev.jsonl bench2/bench2-dev.jsonl; do
    source_file=${SB_DATA2:-kvhack/data}/$f
    [[ -s $source_file ]] || { echo "Missing cached $f" >&2; exit 1; }
    if [[ ! $source_file -ef kvhack/data/$f ]]; then
        mkdir -p "kvhack/data/${f%/*}"
        cp "$source_file" "kvhack/data/$f"
    fi
done
unset SB_DATA2
py=${KVH_PYTHON:-python}
py_dir=$("$py" -c 'import os, sys; print(os.path.dirname(sys.executable))')
export PATH="$py_dir:$PATH"
"$py" -c 'import torch; print(torch.cuda.get_device_name()); assert "H200" in torch.cuda.get_device_name()'
mkdir -p out
assets=(--klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt")
fit_dir=$(mktemp -d out/c29_fit.XXXXXX)
control_weights=${KVH_PRED_WEIGHTS:-}
if [[ -z $control_weights ]]; then
    for cached in out/c25_weights.pt out/c24_weights.pt; do
        if [[ -s $cached ]]; then control_weights=$cached; break; fi
    done
elif [[ ! -s $control_weights ]]; then
    echo "Missing 726 predictor: $control_weights" >&2
    exit 1
fi

seed=${KVH_C28_WEIGHTS:-}
mode=${KVH_C28_LAYERS:-previous}
u_bins=${KVH_C28_BUCKETS:-8}
scale_bins=${KVH_C28_SCALE_BUCKETS:-1}
if [[ -n $seed ]]; then
    [[ -s $seed ]] || { echo "Missing c28 predictor: $seed" >&2; exit 1; }
    case $mode in independent|previous) ;; *) echo "Invalid KVH_C28_LAYERS: $mode" >&2; exit 1 ;; esac
    case $u_bins in 8|16|32) ;; *) echo "Invalid KVH_C28_BUCKETS: $u_bins" >&2; exit 1 ;; esac
    case $scale_bins in 1|2|4) ;; *) echo "Invalid KVH_C28_SCALE_BUCKETS: $scale_bins" >&2; exit 1 ;; esac
    if [[ -z $control_weights ]]; then
        control_weights=$fit_dir/independent.pt
        "$py" -u kvhack/tools/fit_pred.py "${assets[@]}" --layers independent --out "$control_weights" \
            | tee out/c29_control_fit.log
    fi
else
    if [[ ${KVH_C28_LAYERS:-independent} != independent || $u_bins != 8 || $scale_bins != 1 ]]; then
        echo "Supply KVH_C28_WEIGHTS with the selected c28 options" >&2
        exit 1
    fi
    seed=$control_weights
    mode=independent
fi
fit_args=(--layers "$mode")
if [[ -n $seed ]]; then fit_args+=(--temporal-from "$seed"); fi
temporal=$fit_dir/temporal.pt
"$py" -u kvhack/tools/fit_pred.py "${assets[@]}" "${fit_args[@]}" \
    --ctx-temporal linear --out "$temporal" | tee out/c29_fit.log
control_weights=${control_weights:-$temporal}

pk() {
    local name=$1
    shift
    "$py" kvhack/tools/pack_v10.py "${assets[@]}" --unit head --fit all --out-dir "kvhack/out/$name" \
        "$@" KVH_KEEP=0.2 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_TAIL=128 KVH_TAILSTEP=0.5 KVH_SCORE=kvzap \
        | tee "out/pack_$name.log"
}
plain=c29_plain
control=c29_726
base=c29_c28
ctx=(KVH_PRED=ctx KVH_CTX_TABLES=archive KVH_PACK2=1)
pk "$plain" KVH_PRED=0 KVH_PACK2=0
pk "$control" --pred "$control_weights" "${ctx[@]}"
export SB_SETS="mrcr r16 r8 r4"
SB_CANDS="$plain=out/$plain $control=out/$control"
settings=("${ctx[@]}" "KVH_CTX_BUCKETS=$u_bins" "KVH_CTX_SCALE_BUCKETS=$scale_bins")
if [[ $mode == previous ]]; then settings=(--pred-previous-layer "${settings[@]}"); fi
if [[ -n ${KVH_C28_WEIGHTS:-} ]]; then
    pk "$base" --pred "$seed" "${settings[@]}"
    SB_CANDS+=" $base=out/$base"
else
    echo "Using the 726 control as the VK_independent one-pass arm"
fi
for passes in 2 3; do
    name=c29_pass$passes
    pk "$name" --pred "$temporal" "${settings[@]}" "KVH_CTX_PASSES=$passes"
    SB_CANDS+=" $name=out/$name"
done
export SB_CANDS
export SB_PAR=${SB_PAR:-1}
bash kvhack/tools/sbench.sh | tee out/c29_board.log
if grep -Eq ' rc=[1-9][0-9]* rows=' out/c29_board.log; then
    echo "A c29 shard failed. See out/c29_board.log." >&2
    exit 1
fi

# Compare decoded cache bytes on each benchmark input outside the timed runs.
"$py" -u - <<'PY' | tee out/c29_cache.log
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, "kvhack")
import harness
from tools import bench2
from tools.bytes_probe import ArchiveReady, ProbeEncoder

rev = "b968826d9c46dd6066d109eabc6255188de91218"
tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=rev, local_files_only=True)
model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=rev, dtype=torch.bfloat16,
                                                     device_map="cuda", attn_implementation="kvh",
                                                     local_files_only=True).eval()
protocol = f"{harness.PROTOCOL}:model={harness.MODEL}@{rev}"
arms = {name: harness.load_solution(str(Path("kvhack") / path / "compress.py"), model, tok)
        for name, path in (p.split("=") for p in os.environ["SB_CANDS"].split())}
plain = arms["c29_plain"]

def compare(kv, queries, info):
    seen = plain.seen.copy()
    reference = plain.decompress(plain.compress(kv, queries, info))
    same = {}
    for name, codec in arms.items():
        if codec is plain:
            continue
        codec.seen = seen.copy()
        decoded = codec.decompress(codec.compress(kv, queries, info))
        same[name] = all(a.dtype == b.dtype and a.shape == b.shape and
                         torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                         for left, right in zip(reference, decoded, strict=True)
                         for a, b in zip(left, right, strict=True))
        del decoded
    return same

encoder = ProbeEncoder(plain)
encoder.encode = compare
with open("out/c29_cache.jsonl", "w") as proof:
    for shard in os.environ["SB_SETS"].split():
        if shard == "mrcr":
            items = bench2.load_items("kvhack/data/mrcr/mrcr-dev.jsonl")
        else:
            items = harness.load_items([int(shard[1:]) * 1024], 2, "kvh", 2)
            if len(items) != 2 * len(harness.TASKS):
                raise ValueError(f"incomplete RULER input set {shard}")
        for item in items:
            try:
                harness.run_item(model, tok, encoder, None, item)
            except ArchiveReady as captured:
                same, = captured.args
            else:
                raise RuntimeError("the harness did not reach compression")
            harness.check_hooks(model)
            print(json.dumps(dict(shard=shard, id=item["id"], item_hash=harness.item_identity(item),
                                  protocol=protocol, same=same)), file=proof, flush=True)
        print(f"{shard}: compared {len(items)} decoded caches with plain")
PY

"$py" - <<'PY' 2>&1 | tee out/c29_gate.log
import json
import math
import os
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

out = Path("out")
dirs = {name: Path("kvhack") / path for name, path in (p.split("=") for p in os.environ["SB_CANDS"].split())}
plain, control, *candidates = dirs
shards = os.environ["SB_SETS"].split()
threshold = Fraction("70.80") * Fraction("1.002") * Fraction("68.13") / Fraction("68.43")
completed = {}
for shard, arm, rc, count in re.findall(r"^(\w+) (\w+) rc=(\d+) rows=(\d+)", (out / "c29_board.log").read_text(), re.M):
    if int(rc) or (shard, arm) in completed:
        raise SystemExit(f"failed or repeated shard {shard} {arm}")
    completed[shard, arm] = int(count)

def rows(name):
    with (out / f"{name}.jsonl").open() as stream:
        return list(map(json.loads, stream))

def by_id(records):
    items = {r["id"]: r for r in records}
    if not items or len(items) != len(records):
        raise SystemExit("empty or duplicate item IDs")
    return items

proof = rows("c29_cache")
orig, archive = Counter(), Counter()
cache_diff, plain_diff, control_diff = Counter(), Counter(), Counter()
timing = {}
for shard in shards:
    caches = by_id([r for r in proof if r["shard"] == shard])
    base = by_id(rows(f"base_{shard}"))
    runs = {arm: by_id(rows(f"{shard}_{arm}")) for arm in dirs}
    fields = ["pred", "score"]
    if shard == "mrcr":
        fields += ["difflib", "token_f1", "substring", "mrcr"]
    for arm, run in runs.items():
        if completed.get((shard, arm)) != len(run) or run.keys() != base.keys() or run.keys() != caches.keys():
            raise SystemExit(f"incomplete {shard} {arm}")
        for item, r in run.items():
            proof_row = caches[item]
            if (any(r[k] != base[item][k] for k in ("item_hash", "protocol", "orig")) or
                    any(r[k] != proof_row[k] for k in ("item_hash", "protocol"))):
                raise SystemExit(f"{shard} {arm} {item} input or protocol mismatch")
            if min(r["orig"], r["nbytes"]) <= 0:
                raise SystemExit(f"{shard} {arm} {item} invalid byte count")
            orig[arm] += r["orig"]
            archive[arm] += r["nbytes"]
            bad_cache = arm != plain and proof_row["same"][arm] is not True
            bad_plain = any(r[k] != runs[plain][item][k] for k in fields)
            bad_control = any(r[k] != runs[control][item][k] for k in fields)
            if bad_cache or bad_plain or bad_control:
                print(f"{shard} {arm} {item} mismatch: cache={bad_cache} output_663={bad_plain} output_726={bad_control}")
            cache_diff[arm] += bad_cache
            plain_diff[arm] += bad_plain
            control_diff[arm] += bad_control
        if shard == "r16":
            with (out / f"r16_{arm}.jsonl.log").open() as log:
                summary, = [json.loads(line[8:]) for line in log if line.startswith("SUMMARY ")]
            pairs = [(r["t_compress"], r["t_decompress"]) for r in run.values()]
            if not all(math.isfinite(t) and t >= 0 for pair in pairs for t in pair):
                raise SystemExit(f"invalid 16k timing for {arm}")
            paired = max(map(sum, pairs))
            timing[arm] = summary["gpu"], paired
            print(f'{arm} {summary["gpu"]} 16k maxima: compress={max(c for c, d in pairs):.6f}s '
                  f'decompress={max(d for c, d in pairs):.6f}s paired={paired:.6f}s')
    print(f"{shard}: checked cache and outputs on {len(base)} items per arm")

eligible = []
for arm, path in dirs.items():
    size = (path / "assets.pt").stat().st_size
    ratio = Fraction(orig[arm], archive[arm])
    gpu, paired = timing[arm]
    identical = cache_diff[arm] == plain_diff[arm] == control_diff[arm] == 0
    print(f"{arm} pooled={float(ratio):.6f} ({orig[arm]}/{archive[arm]}) assets={size} bytes "
          f"({size / 2**20:.3f} MiB) cache differences={cache_diff[arm]} "
          f"output differences vs 663/726={plain_diff[arm]}/{control_diff[arm]}")
    if arm in candidates and identical and ratio > threshold and size <= (100 << 20) and "H200" in gpu and paired <= 15:
        eligible.append(arm)
print(f"Best measured ratio: {min(candidates, key=archive.__getitem__)}. Strict threshold: {float(threshold):.9f}.")
if cache_diff[control] or plain_diff[control]:
    raise SystemExit("INVALID: 726 differs from plain 663")
if not eligible:
    raise SystemExit("FAIL: no new variant meets every submission condition")
print("PASS: best eligible variant =", min(eligible, key=archive.__getitem__))
PY
