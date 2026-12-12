#!/bin/bash
# Run from the repository root with the model, datasets and fitted bundles cached.
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export KVH_AGNOSTIC=1 KVH_MASKMODE=normal SB_SETS="lb lbv r16 s16 t16 r8"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${KVH_STORE:?set KVH_STORE to the fitted assets directory}"
: "${KVH_DATA:?set KVH_DATA to the cached RULER dataset}"
: "${KVH_C28_WEIGHTS:?set KVH_C28_WEIGHTS to the c28 previous-layer bundle}"
: "${KVH_C29_TEMPORAL:?set KVH_C29_TEMPORAL to the matching c29 temporal bundle}"
py=${KVH_PYTHON:-python}
mkdir -p out
run=$(mktemp -d out/c36.XXXXXX)
echo "c36 run directory: $run"
prices=(0 7 2)
for price in "${prices[@]}"; do
    "$py" kvhack/tools/pack_v10.py --out-dir "$run/lambda$price" \
        --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" --unit head --fit all \
        --pred "$KVH_C28_WEIGHTS" --pred-previous-layer --ctx-temporal-from "$KVH_C29_TEMPORAL" \
        KVH_KEEP=0.16 KVH_NORM_K=row KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_SCORE=kvzap \
        KVH_TAIL=128 KVH_TAILSTEP=0.5 KVH_PRED=ctx KVH_CTX_TABLES=archive KVH_CTX_MODEL=archive \
        KVH_CTX_BUCKETS=16 KVH_CTX_SCALE_BUCKETS=1 KVH_CTX_PASSES=3 KVH_PACK2=1 KVH_SIDE=1 \
        "KVH_VSHRINK=$price"
done

"$py" -u - "$run" "${prices[@]}" <<'PY' | tee "$run/board.log"
import json
import math
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, "kvhack")
import harness
from tools import bench2

root = Path(sys.argv[1])
control, *candidates = [f"lambda{price}" for price in sys.argv[2:]]
revision = "b968826d9c46dd6066d109eabc6255188de91218"
longbench = {"lb": "dev", "lbv": "validation"}
datasets = {}
for shard in os.environ["SB_SETS"].split():
    if shard in longbench:
        split = longbench[shard]
        path = Path(os.environ.get("SB_DATA2") or "kvhack/data") / "bench2" / f"bench2-{split}.jsonl"
        items = bench2.load_items(path, split)
        expected = 39
    else:
        skip, count = {"r": (2, 2), "s": (4, 2), "t": (100, 3)}[shard[0]]
        items = harness.load_items([int(shard[1:]) * 1024], count, "kvh", skip)
        expected = count * len(harness.TASKS)
    if len(items) != expected or len({item["id"] for item in items}) != expected:
        raise ValueError(f"{shard}: expected {expected} distinct items")
    datasets[shard] = items

tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=revision, local_files_only=True)
model = harness.AutoModelForCausalLM.from_pretrained(
    harness.MODEL, revision=revision, dtype=torch.bfloat16, device_map="cuda",
    attn_implementation="kvh", local_files_only=True).eval()
protocol = f"{harness.PROTOCOL}:model={harness.MODEL}@{revision}"
paths = {"identity": "kvhack/solutions/identity.py"}
paths.update({name: str(root / name / "compress.py") for name in [control, *candidates]})
arms = {name: (harness.load_solution(path, model, tok), harness.load_solution(path, model, tok))
        for name, path in paths.items()}
harness.check_hooks(model)


def total(rows, name, field="score"):
    return sum(pair[name][field] for pair in rows)


def performance(rows, name):
    base = total(rows, "identity")
    if base <= 0:
        raise ValueError("zero identity score")
    return 100 * total(rows, name) / base


lb, ruler = [], []
with (root / "paired.jsonl").open("x") as log:
    for shard, items in datasets.items():
        rows = []
        for item in items:
            pair = {}
            for name, (encoder, decoder) in arms.items():
                row = harness.run_item(model, tok, encoder, decoder, item)
                if (row["id"] != item["id"] or min(row["orig"], row["nbytes"]) <= 0
                        or not 0 <= row["score"] <= 1 or (shard in longbench and row["score"] not in (0, 1))):
                    raise ValueError(f"invalid {shard} {name} row for {item['id']}")
                pair[name] = row
            if len({row["orig"] for row in pair.values()}) != 1:
                raise ValueError(f"original byte counts differ for {item['id']}")
            rows.append(pair)
            print(json.dumps(dict(shard=shard, item_hash=harness.item_identity(item), protocol=protocol,
                                  arms=pair)), file=log, flush=True)
        (lb if shard in longbench else ruler).extend(rows)
        for name in arms:
            print(f"{shard} {name} n={len(rows)} score={total(rows, name):.4f} P={performance(rows, name):.4f}")
            if name in candidates:
                wins, losses = [], []
                for pair in rows:
                    before, after = pair[control]["score"], pair[name]["score"]
                    if before != after:
                        (wins if after > before else losses).append(f"{pair[name]['id']}:{before:g}->{after:g}")
                print(f"  flips vs {control}: wins={len(wins)} {wins} losses={len(losses)} {losses}")

pooled = lb + ruler
original = total(pooled, control, "orig")
control_bytes = total(pooled, control, "nbytes")
for name in [control, *candidates]:
    size = total(pooled, name, "nbytes")
    net = total(lb, name) - total(lb, control)
    delta = performance(ruler, name) - performance(ruler, control)
    gain = 100 * (control_bytes / size - 1)
    print(f"{name} pooled={original / size:.6f}x ({original}/{size}) ratio_gain={gain:+.4f}% "
          f"LB={total(lb, name):.0f}/{len(lb)} net={net:+.0f} RULER_P={performance(ruler, name):.4f} "
          f"delta={delta:+.4f}")
    if name in candidates:
        passes = net >= -1 and (delta >= -0.5 or math.isclose(delta, -0.5, abs_tol=1e-10))
        print(f"{name} board_candidate={passes and 100 * control_bytes >= 104 * size}")
PY
