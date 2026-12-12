#!/bin/bash
# From the repo root inside an allocation. V20_STAGE=probe or dev runs a cheaper screen.
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 KVH_AGNOSTIC=1 KVH_MASKMODE=normal
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
: "${KVH_STORE:?set KVH_STORE to the fitted assets directory}"
: "${KVH_DATA:?set KVH_DATA to the cached RULER directory}"
KVH_STORE=$(cd "$KVH_STORE" && pwd)
KVH_DATA=$(cd "$KVH_DATA" && pwd)
export KVH_STORE KVH_DATA
py_dir=$("${KVH_PYTHON:-python}" -c 'import os, sys; print(os.path.dirname(sys.executable))')
export PATH="$py_dir:$PATH"
stage=${V20_STAGE:-full}
case "$stage" in
    probe|gate|swap|alloc|pair) sets="lb mrcr r16" ;;
    dev) sets="lb mrcr r16" ;;
    full) sets="lb lbv lbt mrcr r16 s16 t16 r8" ;;
    *) echo "V20_STAGE must be probe, gate, swap, alloc, pair, dev or full" >&2; exit 2 ;;
esac
if [[ $stage != probe && $stage != gate ]]; then
    : "${KVH_C28_WEIGHTS:?set KVH_C28_WEIGHTS to the previous-layer VK predictor}"
    : "${KVH_C29_TEMPORAL:?set KVH_C29_TEMPORAL to its three-pass bundle}"
fi
data=${SB_DATA2:-kvhack/data}
unset SB_DATA2
# sbench writes fixed file names. Give it a fresh output and local data directory.
mkdir -p out
run=$(mktemp -d out/v20.XXXXXX)
echo "v20 $stage directory $run"
mkdir -p "$run/kvhack/data/bench2" "$run/kvhack/data/mrcr"
ln -s ../../../kvhack/{harness.py,solutions,tools} "$run/kvhack/"
for file in bench2/bench2-dev.jsonl mrcr/mrcr-dev.jsonl; do
    test -s "$data/$file" || { echo "Missing cached $file" >&2; exit 2; }
    cp "$data/$file" "$run/kvhack/data/$file"
done
if [[ $stage == full ]]; then
    cp "$data"/bench2/bench2-{validation,test}.jsonl "$run/kvhack/data/bench2/"
fi
for n in 4096 16384; do
    test -s "$KVH_DATA/$n/test-00000-of-00001.parquet" || { echo "Missing cached RULER $n" >&2; exit 2; }
done
if [[ $stage == full ]]; then test -s "$KVH_DATA/8192/test-00000-of-00001.parquet"; fi

qk=${V20_QK:-$run/qk.pt}
if [[ ! -s $qk ]]; then
    if [[ -n ${V20_QK:-} ]]; then echo "Missing V20_QK" >&2; exit 2; fi
    python kvhack/tools/fit_qk.py --out "$qk" > "$run/qk.log" 2>&1 || { tail "$run/qk.log"; exit 3; }
    tail -1 "$run/qk.log"
fi
common=(--klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" --unit head --fit all)
if [[ $stage == gate ]]; then
    # P02: the probe's pack, contexts and calibration, with per-(layer, KV head) acceptance on disjoint positions.
    python kvhack/tools/pack_v20.py "${common[@]}" --qk "$qk" --out-dir "$run/probe" \
        KVH_KEEP=0.09 KVH_STEP_K=1.85 KVH_STEP_V=1.8 KVH_TAIL=128 KVH_TAILSTEP=0.44 KVH_QK=0.5 \
        > "$run/pack_probe.log"
    python -u kvhack/tools/gate_v20.py "$run" | tee "$run/gate.log"
    exit "${PIPESTATUS[0]}"
fi
if [[ $stage == probe ]]; then
    # No entropy coder, serialized cache or generation needed for a fixed-query comparison.
    python kvhack/tools/pack_v20.py "${common[@]}" --qk "$qk" --out-dir "$run/probe" \
        KVH_KEEP=0.09 KVH_STEP_K=1.85 KVH_STEP_V=1.8 KVH_TAIL=128 KVH_TAILSTEP=0.44 KVH_QK=0.5 \
        > "$run/pack_probe.log"
    python -u - "$run" <<'PY' | tee "$run/probe.log"
import sys
from pathlib import Path
import torch
sys.path.insert(0, "kvhack")
import harness
from tools import bench2

root = Path(sys.argv[1])
data = root / "kvhack/data"
revision = "b968826d9c46dd6066d109eabc6255188de91218"
tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=revision, local_files_only=True)
model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=revision, local_files_only=True,
    dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
encoder = harness.load_solution(str(root / "probe/compress.py"), model, tok)


@torch.no_grad()
def measure(context):
    sep = "\u2063KVHSPLIT\u2063"
    prompt = tok.apply_chat_template([dict(role="user", content=context + sep)], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt.split(sep)[0], return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    cache = harness.DynamicCache()
    hooks = []
    try:
        for li, layer in enumerate(model.model.layers):
            hooks.append(layer.self_attn.register_forward_pre_hook(
                lambda m, a, kw, li=li: encoder.observe_prefill(li, kw["hidden_states"], None, None, None),
                with_kwargs=True))
        model.model(input_ids=ids, past_key_values=cache, use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    kv = [(layer.keys, layer.values) for layer in cache.layers]
    errors = encoder.diagnose(kv, dict(input_ids=ids))
    harness.check_hooks(model)
    return torch.tensor(errors, dtype=torch.float64)


ruler = harness.load_items([16384], 1, "kvh", 2)
items = {"lb": bench2.load_items(data / "bench2/bench2-dev.jsonl", "dev")[:2],
         "mrcr": bench2.load_items(data / "mrcr/mrcr-dev.jsonl")[:2],
         "r16": [x for x in ruler if x["task"] in ("niah_multikey_3", "vt")]}
total = torch.zeros(3, dtype=torch.float64)
passed = True
for name, rows in items.items():
    if len(rows) != 2:
        raise SystemExit(f"incomplete probe {name}")
    errors = sum(measure(item["context"]) for item in rows)
    if not errors.isfinite().all() or errors[0] <= 0:
        raise SystemExit(f"invalid errors {name}")
    print(name, "SSE before/continuous/grid", errors.tolist(), "reductions", (1 - errors[1:] / errors[0]).tolist())
    total += errors
    passed &= bool(errors[2] <= 1.02 * errors[0])
print("pooled reductions", (1 - total[1:] / total[0]).tolist())
print("probe passes", passed and bool(total[2] <= .95 * total[0]))
PY
    exit 0
fi

pred=(--pred "$KVH_C28_WEIGHTS" --pred-previous-layer --ctx-temporal-from "$KVH_C29_TEMPORAL")
coding=(KVH_SCORE=kvzap KVH_TAIL=128 KVH_PRED=ctx KVH_CTX_TABLES=archive KVH_CTX_MODEL=archive
        KVH_CTX_BUCKETS=16 KVH_CTX_SCALE_BUCKETS=1 KVH_CTX_PASSES=3 KVH_PACK2=1 KVH_SIDE=0)
if [[ $stage == swap ]]; then
    # P03: keep .08 on the full lossless stack, trading up to 16 rows per (layer, KV head) at the boundary.
    python kvhack/tools/pack_v20.py "${common[@]}" "${pred[@]}" --qk "$qk" --out-dir "$run/probe" "${coding[@]}" \
        KVH_MATCH=0 KVH_SWAP=16 KVH_KEEP=0.08 KVH_STEP_K=1.85 KVH_STEP_V=1.8 KVH_TAILSTEP=0.44 KVH_QK=0.5 \
        > "$run/pack_probe.log"
    python -u kvhack/tools/swap_v20.py "$run" | tee "$run/swap.log"
    exit "${PIPESTATUS[0]}"
fi
if [[ $stage == alloc ]]; then
    # P04: plain keep .08 on the full lossless stack; the allocation is a no-wire diagnostic.
    python kvhack/tools/pack_v20.py "${common[@]}" "${pred[@]}" --qk "$qk" --out-dir "$run/probe" "${coding[@]}" \
        KVH_MATCH=0 KVH_KEEP=0.08 KVH_STEP_K=1.85 KVH_STEP_V=1.8 KVH_TAILSTEP=0.44 KVH_QK=0.5 > "$run/pack_probe.log"
    python -u kvhack/tools/alloc_v20.py "$run" | tee "$run/alloc.log"
    exit "${PIPESTATUS[0]}"
fi
if [[ $stage == pair ]]; then
    # P05: real archives and a small paired generation on fresh public items: RULER 16k (offset 6, one item for each
    # of four tasks), LongBench validation[:4], MRCR validation[:4]. Identity, keep .20, keep .08, allocated keep .08.
    cp "$data/bench2/bench2-validation.jsonl" "$run/kvhack/data/bench2/"
    cp "$data/mrcr/mrcr-validation.jsonl" "$run/kvhack/data/mrcr/"
    same=(KVH_STEP_K=1.85 KVH_STEP_V=1.8 KVH_TAILSTEP=0.44 KVH_QK=0.5)
    python kvhack/tools/pack_v10.py "${common[@]}" "${pred[@]}" --qk "$qk" --out-dir "$run/kvhack/out/a20" \
        "${coding[@]}" KVH_KEEP=0.20 "${same[@]}" > "$run/pack_a20.log"
    python kvhack/tools/pack_v10.py "${common[@]}" "${pred[@]}" --qk "$qk" --out-dir "$run/kvhack/out/p08" \
        "${coding[@]}" KVH_KEEP=0.08 "${same[@]}" > "$run/pack_p08.log"
    python kvhack/tools/pack_v20.py "${common[@]}" "${pred[@]}" --qk "$qk" --out-dir "$run/kvhack/out/alloc" \
        "${coding[@]}" KVH_MATCH=0 KVH_ALLOC=1 KVH_KEEP=0.08 "${same[@]}" > "$run/pack_alloc.log"
    export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 KVH_AGNOSTIC=1 KVH_O="$PWD/$run/kvhack/out"
    export rev=b968826d9c46dd6066d109eabc6255188de91218
    one() {
        local arm=$1 family=$2 sol=solutions/identity.py
        [[ $arm != identity ]] && sol=out/$arm/compress.py
        case $family in
            ruler) set -- harness.py "$sol" --skip 6 --per-task 1 --lengths 16384 \
                       --tasks niah_multikey_3,vt,qa_1,qa_2 ;;
            lb) set -- tools/bench2.py --solution "$sol" --split validation --limit 4 ;;
            mrcr) set -- tools/bench2.py --solution "$sol" --data data/mrcr/mrcr-validation.jsonl --limit 4 ;;
        esac
        (cd "$KVH_O/.." && timeout 480 python "$@" --revision "$rev" --out "$KVH_O/${family}_$arm.jsonl" \
            > "$KVH_O/${family}_$arm.log" 2>&1)
        echo "$family $arm rc=$? rows=$(grep -c . "$KVH_O/${family}_$arm.jsonl" 2>/dev/null) $(date +%H:%M:%S)"
    }
    export -f one
    for arm in alloc identity p08 a20; do for family in mrcr lb ruler; do echo "$arm $family"; done; done |
        xargs -P "${SB_PAR:-6}" -L 1 bash -c 'one "$@"' _
    python - "$KVH_O" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
metrics = {"ruler": ["score"], "lb": ["token_f1", "substring"], "mrcr": ["difflib", "substring"]}
load = lambda f, a: {r["id"]: r for r in map(json.loads, open(out / f"{f}_{a}.jsonl"))} if (out / f"{f}_{a}.jsonl").exists() else {}
totals = {}
for family, names in metrics.items():
    base = load(family, "identity")
    for arm in ("identity", "a20", "p08", "alloc"):
        run = load(family, arm)
        if not run or not base or set(run) != set(base):
            print(family, arm, "missing or incomplete", len(run), "of", len(base))
            continue
        assert all(run[i]["item_hash"] == base[i]["item_hash"] for i in run)
        orig, nbytes = sum(r["orig"] for r in run.values()), sum(r["nbytes"] for r in run.values())
        parts = []
        for m in names:
            s, b = sum(r[m] for r in run.values()), sum(base[i][m] for i in run)
            parts.append(f"{m} {s:.3f}/{b:.3f} P={100 * s / b:.2f}" if b else f"{m} {s:.3f}/0")
        t = totals.setdefault(arm, [0, 0, 0.0, 0.0, 0.0])
        t[0] += orig; t[1] += nbytes; t[2] += sum(r[names[0]] for r in run.values())
        t[3] += sum(base[i][names[0]] for i in run); t[4] = max(t[4], max(r["t_total"] for r in run.values()))
        print(f"{family:5s} {arm:8s} n={len(run)} bytes={nbytes} ratio={orig / nbytes:.2f} "
              f"max_t={max(r['t_total'] for r in run.values()):.1f}s", " | ".join(parts))
for arm, (orig, nbytes, s, b, t) in totals.items():
    print(f"pooled {arm:8s} bytes={nbytes} ratio={orig / nbytes:.2f} primary-metric P={100 * s / b:.2f} max_t={t:.1f}s")
PY
    exit 0
fi
cands=""
pack_arm() {
    local name=$1 version=$2 keep=$3 k=$4 v=$5 tail=$6 gain=$7
    local args=("${common[@]}" "${pred[@]}")
    if [[ $gain != 0 ]]; then args+=(--qk "$qk"); fi
    python "kvhack/tools/pack_$version.py" "${args[@]}" \
        --out-dir "$run/kvhack/out/$name" "${coding[@]}" "KVH_KEEP=$keep" "KVH_STEP_K=$k" "KVH_STEP_V=$v" \
        "KVH_TAILSTEP=$tail" "KVH_QK=$gain" > "$run/pack_$name.log" 2>&1 || { tail "$run/pack_$name.log"; exit 4; }
    tail -1 "$run/pack_$name.log"
    cands+=" $name=out/$name"
}
pack_arm p20  v10 0.20 1.60 1.50 0.50 0
pack_arm z09  v10 0.09 1.85 1.80 0.44 0.5
pack_arm am09 v20 0.09 1.85 1.80 0.44 0.5
if [[ $stage == full ]]; then pack_arm am08 v20 0.08 1.60 1.50 0.50 0.5; fi

export SB_SETS="$sets" SB_CANDS="$cands" SB_PAR=${SB_PAR:-${SB_GPUS:-1}}
cd "$run"
bash kvhack/tools/sbench.sh | tee sbench.log

# sbench summarizes F1 and difflib for two families. Use the harness containment field for decisions.
python - "$stage" <<'PY' | tee containment.log
import json
import math
import os
import sys
from pathlib import Path

arms = [pair.split("=")[0] for pair in os.environ["SB_CANDS"].split()]
sizes = dict(lb=39, lbv=39, lbt=78, mrcr=24, r16=26, s16=26, t16=39, r8=26)
groups = dict(lb=[], mrcr=[], ruler=[])
for shard in os.environ["SB_SETS"].split():
    family = shard if shard == "mrcr" else ("lb" if shard.startswith("lb") else "ruler")
    items = {}
    for arm in ["identity", *arms]:
        stem = f"base_{shard}" if arm == "identity" else f"{shard}_{arm}"
        with Path(f"out/{stem}.jsonl").open() as stream:
            rows = list(map(json.loads, stream))
        index = {row["id"]: row for row in rows}
        if len(rows) != sizes[shard] or len(index) != len(rows):
            raise SystemExit(f"incomplete or duplicate rows in {stem}")
        items[arm] = index
    for key, base in items["identity"].items():
        pair = {a: index[key] for a, index in items.items()}
        for row in pair.values():
            if (not row["item_hash"] or not row["protocol"].startswith("agnostic:mask=normal:")
                    or any(row[k] != base[k] for k in ("item_hash", "protocol", "orig", "n"))
                    or not 0 <= row["score"] <= 1 or min(row["orig"], row["nbytes"]) <= 0
                    or any(not math.isfinite(row[k]) or row[k] < 0 for k in ("t_compress", "t_decompress", "t_total"))):
                raise SystemExit(f"invalid or unpaired row in {shard} {key}")
        groups[family].append((shard, pair))

all_rows = sum(groups.values(), [])
groups["pooled"] = all_rows
for arm in arms:
    passes = True
    for family, rows in groups.items():
        values = lambda name: sum(pair[name]["score"] for _, pair in rows)
        den = values("identity")
        if not den:
            raise SystemExit(f"zero identity denominator for {family}")
        score = values(arm)
        p = 100 * score / den
        packed = sum(pair[arm]["nbytes"] for _, pair in rows)
        ratio = sum(pair[arm]["orig"] for _, pair in rows) / packed
        retained = lambda name: sum(pair["identity"]["score"] == pair[name]["score"] == 1 for _, pair in rows)
        delta = [pair[arm]["score"] - pair["p20"]["score"] for _, pair in rows]
        wins, losses = sum(x > 0 for x in delta), sum(x < 0 for x in delta)
        print(f"{arm} {family} n={len(rows)} score={score:.3f}/{den:.3f} P={p:.2f} ratio={ratio:.3f} "
              f"vs p20 +{wins}/-{losses} net={sum(delta):+.3f} retained={retained(arm)}/{retained('identity')}")
        passes &= p >= 95
        if family in ("lb", "mrcr"):
            passes &= retained(arm) >= retained("p20")
        elif family == "ruler":
            passes &= sum(delta) >= -1
            multi = [pair for _, pair in rows if pair[arm]["task"].startswith("niah_multikey")]
            print("multi-key score vs p20", sum(x[arm]["score"] for x in multi), sum(x["p20"]["score"] for x in multi))
        else:
            passes &= ratio >= 150
    timed = [pair[arm] for shard, pair in all_rows if shard.endswith("16") or pair[arm]["n"] >= 16384]
    worst = max(x["t_compress"] + x["t_decompress"] for x in timed)
    print(f"{arm} max16k_pair={worst:.3f}s max_total={max(pair[arm]['t_total'] for _, pair in all_rows):.3f}s")
    if arm.startswith("am") and sys.argv[1] == "full":
        print(arm, "local screen passes", passes and worst <= 15)
dev = [(s, x) for s, x in all_rows if s in ("lb", "mrcr", "r16")]
gain = sum(x["am09"]["score"] - x["z09"]["score"] for _, x in dev)
copy = sum(x["am09"]["score"] - x["z09"]["score"] for s, x in dev if s == "mrcr")
cost = sum(x["am09"]["nbytes"] for _, x in dev) / sum(x["z09"]["nbytes"] for _, x in dev)
print(f"am09 vs z09 dev net={gain:+.3f} mrcr={copy:+.3f} byte_factor={cost:.4f}",
      "dev screen passes", gain > 0 and copy >= 0 and cost <= 1.05)
PY
