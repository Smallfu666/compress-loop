#!/bin/bash
# Run from the repo root in an existing H200 allocation with cached dev data.
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export KVH_AGNOSTIC=1 KVH_MASKMODE=normal SB_SETS="mrcr r16 r8 r4"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${KVH_STORE:?set KVH_STORE to the fitted assets directory}"
: "${KVH_DATA:?set KVH_DATA to the cached RULER dataset}"
: "${KVH_C28_WEIGHTS:?set KVH_C28_WEIGHTS to the c28 previous-layer bundle}"
: "${KVH_C29_TEMPORAL:?set KVH_C29_TEMPORAL to the matching c29 temporal bundle}"
case "${C33_PARAM:-0}" in 0) model=archive ;; 1) model=param ;; *) echo "C33_PARAM expects 0 or 1" >&2; exit 1 ;; esac
case "${C33_SIDE:-0}" in 0|1) ;; *) echo "C33_SIDE expects 0 or 1" >&2; exit 1 ;; esac

py=${KVH_PYTHON:-python}
mkdir -p out
run=$(mktemp -d out/c33.XXXXXX)
echo "c33 run directory: $run"
common=(--klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" --unit head --fit all)
pred=(--pred "$KVH_C28_WEIGHTS" --pred-previous-layer --ctx-temporal-from "$KVH_C29_TEMPORAL")
full=(KVH_PRED=ctx KVH_CTX_TABLES=archive KVH_CTX_BUCKETS=16 KVH_CTX_SCALE_BUCKETS=1
      KVH_CTX_PASSES=3 KVH_PACK2=1 "KVH_CTX_MODEL=$model" "KVH_SIDE=${C33_SIDE:-0}")
keeps=(0.18 0.16 0.14 0.12)
for keep in "${keeps[@]}"; do
    settings=("KVH_KEEP=$keep" KVH_NORM_K=row KVH_STEP_K=1.6 KVH_STEP_V=1.5
              KVH_SCORE=kvzap KVH_TAIL=128 KVH_TAILSTEP=0.5)
    "$py" kvhack/tools/pack_v10.py "${common[@]}" --out-dir "$run/k16v15_krow_p${keep#0.}" \
        "${settings[@]}" KVH_PRED=0 KVH_PACK2=0
    "$py" kvhack/tools/pack_v10.py "${common[@]}" --out-dir "$run/krow_full_p${keep#0.}" \
        "${pred[@]}" "${settings[@]}" "${full[@]}"
done

"$py" -u - "$run" "${keeps[@]}" <<'PY' | tee "$run/board.log"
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
gpu = torch.cuda.get_device_name()
if "H200" not in gpu:
    raise SystemExit(f"c33 timing requires H200, found {gpu}")
rev = "b968826d9c46dd6066d109eabc6255188de91218"
datasets = {}
for shard in os.environ["SB_SETS"].split():
    if shard == "mrcr":
        path = Path(os.environ.get("SB_DATA2") or "kvhack/data") / "mrcr/mrcr-dev.jsonl"
        items = bench2.load_items(path)
    else:
        items = harness.load_items([int(shard[1:]) * 1024], 2, "kvh", 2)
        if len(items) != 2 * len(harness.TASKS):
            raise SystemExit(f"incomplete RULER dev2 shard {shard}")
    if not items or len({item["id"] for item in items}) != len(items):
        raise SystemExit(f"empty shard or duplicate item in {shard}")
    datasets[shard] = items

tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=rev, local_files_only=True)
model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=rev, dtype=torch.bfloat16,
                                                     device_map="cuda", attn_implementation="kvh",
                                                     local_files_only=True).eval()
protocol = f"{harness.PROTOCOL}:model={harness.MODEL}@{rev}"


class Arm:
    def __init__(self, name):
        self.name = name
        path = str(root / name / "compress.py")
        self.encoder = harness.load_solution(path, model, tok)
        self.decoder = harness.load_solution(path, model, tok)
        self.rows = []

    def decompress(self, archive):
        # Keep the exact return value used for generation. Compare it after run_item returns.
        self.cache = self.decoder.decompress(archive)
        return self.cache

    def measure(self, shard, item):
        row = harness.run_item(model, tok, self.encoder, self, item)
        if row["id"] != item["id"] or min(row["orig"], row["nbytes"]) <= 0:
            raise ValueError(f"invalid harness row for {self.name} {item['id']}")
        times = (row["t_compress"], row["t_decompress"])
        if not all(math.isfinite(t) and t >= 0 for t in times):
            raise ValueError(f"invalid timing for {self.name} {item['id']}")
        if shard == "mrcr":
            row.update(bench2.score_row(row["pred"], item["answer"]))
            row["mrcr"] = bench2.mrcr_score(row["pred"], item["answer"], item.get("random_string_to_prepend", ""))
        self.rows.append(dict(row, shard=shard))
        cache = self.cache
        del self.cache
        return row, cache

    def report(self):
        raw = sum(r["orig"] for r in self.rows)
        size = sum(r["nbytes"] for r in self.rows)
        assets = (root / self.name / "assets.pt").stat().st_size
        times = [(r["t_compress"], r["t_decompress"]) for r in self.rows if r["shard"] == "r16"]
        paired = max(c + d for c, d in times)
        print(f"{self.name} items={len(self.rows)} pooled={raw / size:.6f}x ({raw}/{size}) "
              f"assets={assets} bytes ({assets / 2**20:.3f} MiB) {gpu} 16k maxima "
              f"compress={max(c for c, d in times):.6f}s decompress={max(d for c, d in times):.6f}s "
              f"compress+decompress={paired:.6f}s")
        return assets <= (100 << 20) and paired <= 15


def same_cache(reference, decoded):
    if len(reference) != len(decoded):
        return False
    for left, right in zip(reference, decoded):
        if len(left) != 3 or len(right) != 3:
            return False
        for a, b in zip(left, right):
            if a.shape != b.shape or a.dtype != b.dtype:
                return False
            if not torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8).cpu()):
                return False
    return True


def measure_pair(keep):
    suffix = keep.split(".")[1]
    plain, full = Arm(f"k16v15_krow_p{suffix}"), Arm(f"krow_full_p{suffix}")
    differences = 0
    with (root / f"p{suffix}.jsonl").open("x") as log:
        for shard, items in datasets.items():
            output_fields = ("pred", "score", *bench2.METRICS, "mrcr") if shard == "mrcr" else ("pred", "score")
            for item in items:
                base, reference = plain.measure(shard, item)
                reference = [[t.cpu() for t in layer] for layer in reference]
                result, decoded = full.measure(shard, item)
                equal_cache = same_cache(reference, decoded)
                del reference, decoded
                if base["orig"] != result["orig"]:
                    raise ValueError(f"{shard} {item['id']} original byte counts differ")
                equal_output = all(base[field] == result[field] for field in output_fields)
                if not (equal_cache and equal_output):
                    differences += 1
                    print(f"{full.name} {shard} {item['id']} equal_cache={equal_cache} equal_output={equal_output}")
                print(json.dumps(dict(shard=shard, item_hash=harness.item_identity(item), protocol=protocol,
                                      plain=base, full=result, equal_cache=equal_cache, equal_output=equal_output)),
                      file=log, flush=True)
            print(f"{full.name} checked {shard} items={len(items)}")
    plain.report()
    within_limits = full.report()
    usable = differences == 0 and within_limits
    print(f"{full.name} differing_items={differences} usable={usable}")
    return usable


results = [measure_pair(keep) for keep in sys.argv[2:]]
if not all(results):
    raise SystemExit("One or more c33 full-coder arms failed the usability rule")
PY
