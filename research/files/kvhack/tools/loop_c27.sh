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

plain=c27_k16v15
integer=c27_k16v15_int_pack2
adaptive=c27_k16v15_ctx_archive_pack2
fixed=c27_k16v15_ctx_fixed_pack2
tables=out/c27_fixed_weights.pt
KVH_TAIL=128 "$py" -u kvhack/tools/fit_pred.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --ctx-from "$weights" --out "$tables" | tee out/c27_fit.log

pk "$plain" KVH_PRED=0 KVH_PACK2=0
pk c27_probe_int --pred "$weights" KVH_PRED=int
pk c27_probe_archive --pred "$weights" KVH_PRED=ctx KVH_CTX_TABLES=archive
pk c27_probe_fixed --pred "$tables" KVH_PRED=ctx KVH_CTX_TABLES=fixed

"$py" -u - <<'PY' | tee out/c27_bytes.log
import json
import os
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, "kvhack")
import harness
from solutions import v10
from tools import bench2
from tools.bytes_probe import ArchiveReady, ProbeEncoder, archive_size, tensor_sizes
from tools.pack_v10 import choose_pack2_layout

rev = "b968826d9c46dd6066d109eabc6255188de91218"
if not harness.AGNOSTIC or not torch.cuda.is_available():
    raise SystemExit("the byte probe requires the question-agnostic CUDA harness")
items = []
for length in (4096, 16384):
    sample = [r for r in harness.load_items([length], 1, "kvh", 2) if r["task"] in ("niah_single_1", "vt")]
    if len(sample) != 2:
        raise SystemExit(f"incomplete RULER probe at {length}")
    items.extend(sample)
mrcr = bench2.load_items(str(Path(os.getenv("SB_DATA2") or "kvhack/data") / "mrcr/mrcr-dev.jsonl"), "dev")[:2]
if len(mrcr) != 2:
    raise SystemExit("the byte probe requires two MRCR dev items")
items.extend(mrcr)
tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=rev)
model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=rev, dtype=torch.bfloat16,
                                                     device_map="cuda", attn_implementation="kvh").eval()

def load(name):
    return harness.load_solution(f"kvhack/out/{name}/compress.py", model, tok)

plain = load("c27_k16v15")
arms = {name: load(f"c27_probe_{suffix}") for name, suffix in
        (("int", "int"), ("ctx_archive", "archive"), ("ctx_fixed", "fixed"))}

def measure(kv, queries, info):
    seen = plain.seen.copy()
    reference = plain.decompress(plain.compress(kv, queries, info))
    rows = []
    for name, codec in arms.items():
        codec.seen = seen.copy()
        obj = codec.compress(kv, queries, info)
        stream = obj["rans"]
        if codec.pack2 or obj["pred"] != ("int" if name == "int" else "ctx"):
            raise ValueError(f"{name} probe loaded the wrong codec")
        if name.startswith("ctx") and ("freq" in stream) != (name == "ctx_archive"):
            raise ValueError(f"{name} probe used the wrong table policy")
        masked = v10._pack2_fields(obj)
        blob = v10._pack2_blob(masked, compact_tables=False)
        compact = v10._pack2_blob(masked)
        variants = dict(mask=archive_size(masked), blob=archive_size(blob), blob_tables=archive_size(compact))
        if compact["pack2"].numel() != blob["pack2"].numel() and variants["blob_tables"] >= variants["blob"]:
            raise ValueError(f"{name} compact table coding did not save serialized bytes")
        decoded = codec.decompress(compact)
        for layer, (left, right) in enumerate(zip(reference, decoded, strict=True)):
            for a, b in zip(left, right, strict=True):
                if (a.shape != b.shape or a.dtype != b.dtype
                        or not torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))):
                    raise ValueError(f"{name} changed decoded cache bytes in layer {layer}")
        parts = {k: sum(tensor_sizes(v)) for k, v in obj.items() if k != "rans" and sum(tensor_sizes(v))}
        parts.update({f"rans_{k}": v.nbytes for k, v in stream.items() if isinstance(v, torch.Tensor)})
        total = archive_size(obj)
        parts["pickle_zip"] = total - sum(parts.values())
        rows.append(dict(arm=name, n=info["context_length"], archive_bytes=total, parts=parts,
                         symbols=stream["n"], archive_variants=variants, decoded_bit_identical=True))
    return rows

probe = ProbeEncoder(plain)
probe.encode = measure
totals = {name: Counter() for name in arms}
parts = {name: Counter() for name in arms}
with open("out/c27_bytes.jsonl", "w") as out:
    for item in items:
        try:
            harness.run_item(model, tok, probe, None, item)
        except ArchiveReady as captured:
            rows, = captured.args
        else:
            raise RuntimeError("the harness did not reach compression")
        harness.check_hooks(model)
        for row in rows:
            print(json.dumps(dict(row, id=item["id"], item_hash=harness.item_identity(item),
                                  protocol=harness.PROTOCOL, revision=rev)), file=out, flush=True)
            totals[row["arm"]].update(row["archive_variants"])
            parts[row["arm"]].update(row["parts"])
for arm in arms:
    print("PROBE", json.dumps(dict(arm=arm, items=len(items), layout=choose_pack2_layout(totals[arm]),
                                   archive_variants=totals[arm], parts=parts[arm])))
PY

pk "$integer" --pred "$weights" --bytes-probe out/c27_bytes.jsonl KVH_PRED=int KVH_PACK2=1
pk "$adaptive" --pred "$weights" --bytes-probe out/c27_bytes.jsonl KVH_PRED=ctx KVH_CTX_TABLES=archive KVH_PACK2=1
pk "$fixed" --pred "$tables" --bytes-probe out/c27_bytes.jsonl KVH_PRED=ctx KVH_CTX_TABLES=fixed KVH_PACK2=1

export SB_SETS="mrcr r16 r8 r4"
export SB_CANDS="$plain=out/$plain $integer=out/$integer $adaptive=out/$adaptive $fixed=out/$fixed"
export SB_PAR=${SB_PAR:-${SB_GPUS:-1}}
bash kvhack/tools/sbench.sh | tee out/c27_board.log

"$py" - <<'PY' | tee out/c27_gate.log
import json
import math
import os
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

from kvhack.tools.bytes_probe import record_table

out = Path("out")
arms = [pair.split("=")[0] for pair in os.environ["SB_CANDS"].split()]
plain = arms[0]
ctx = arms[2:]
sets = os.environ["SB_SETS"].split()
completed = {}
for shard, arm, rc, count in re.findall(r"^(\w+) (\w+) rc=(\d+) rows=(\d+)", (out / "c27_board.log").read_text(), re.M):
    key = (shard, arm)
    if int(rc) or key in completed:
        raise SystemExit(f"failed or repeated shard {key} rc={rc}")
    completed[key] = int(count)

def items(stem):
    with (out / f"{stem}.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    by_id = {r["id"]: r for r in rows}
    if not by_id or len(by_id) != len(rows):
        raise SystemExit(f"{stem} empty or duplicate item IDs")
    return by_id

original, archived, changed = Counter(), Counter(), Counter()
timings = {}
for shard in sets:
    base = items(f"base_{shard}")
    control = items(f"{shard}_{plain}")
    fields = ["pred", "score"]
    if shard == "mrcr":
        fields += ["difflib", "mrcr", "substring", "token_f1"]
    for arm in arms:
        run = control if arm == plain else items(f"{shard}_{arm}")
        if completed.get((shard, arm)) != len(run) or run.keys() != base.keys() or run.keys() != control.keys():
            raise SystemExit(f"{shard} {arm} incomplete run or mismatched item IDs")
        differences = 0
        for item, r in run.items():
            if any(r[k] != base[item][k] for k in ("item_hash", "protocol", "orig")):
                raise SystemExit(f"{shard} {arm} {item} mismatched item, protocol or original size")
            if min(r["orig"], r["nbytes"]) <= 0:
                raise SystemExit(f"{shard} {arm} {item} invalid byte count")
            original[arm] += r["orig"]
            archived[arm] += r["nbytes"]
            mismatch = [k for k in fields if r[k] != control[item][k]]
            if mismatch:
                differences += 1
                print(f"{shard} {arm} {item} differs from plain in {mismatch}")
        changed[arm] += differences
        print(f"{shard} {arm} compared {len(base)} items to plain, {differences} differing items")
        if shard == "r16":
            pairs = [(r["t_compress"], r["t_decompress"]) for r in run.values()]
            if not all(math.isfinite(t) and t >= 0 for pair in pairs for t in pair):
                raise SystemExit(f"{arm} invalid 16k timing")
            with (out / f"r16_{arm}.jsonl.log").open() as log:
                summary, = [json.loads(line[8:]) for line in log if line.startswith("SUMMARY ")]
            gpu, both = summary["gpu"], max(map(sum, pairs))
            timings[arm] = gpu, both
            print(f"{arm} r16 {gpu} max compress={max(c for c, d in pairs):.6f}s "
                  f"decompress={max(d for c, d in pairs):.6f}s max paired sum={both:.6f}s")

table = ["| Arm | Original / archived bytes | Pooled ratio | Max 16k paired time | Different items |",
         "|---|---:|---:|---:|---:|"]
eligible = []
for arm in arms:
    gpu, both = timings[arm]
    ratio = Fraction(original[arm], archived[arm])
    print(f"{arm} pooled ratio={float(ratio):.6f} ({original[arm]}/{archived[arm]} bytes)")
    table.append(f"| {arm} | {original[arm]:,} / {archived[arm]:,} | {float(ratio):.6f} | "
                 f"{both:.6f} s ({gpu}) | {changed[arm]} |")
    if (arm in ctx and changed[arm] == 0 and ratio > Fraction("64.589")
            and "H200" in gpu and both <= 15):
        eligible.append(arm)
if eligible:
    best = min(eligible, key=archived.__getitem__)
    decision = f"PASS {best}, rank 6 threshold {'cleared' if original[best] > 66 * archived[best] else 'not cleared'}."
else:
    decision = "FAIL. No ctx arm qualifies."
print("c27 submission gate", decision)
record_table(Path("kvhack/notes/loop_c27.md"), "benchmark", [*table, "", decision])
raise SystemExit(0 if eligible else 1)
PY
