#!/bin/bash
# Sharded bench for the search loop. Every candidate in SB_CANDS ("name=dir ...", dir holds compress.py and its
# assets, relative to kvhack/) runs on RULER dev2 (--skip 2 --per-task 2, one shard per length), bench2 LongBench dev and MRCR dev, all
# shards at once over SB_GPUS GPUs. Identity runs are cached under $KVH_STORE/base/<rev8>/ and reused by later jobs.
# SB_SETS picks the shards (default r16 mrcr r8 lb r4; s4/s8/s16 are the dev3 slice, --skip 4; mval / mtest are MRCR validation / test; lbv / lbt are LongBench validation / test; t4/t8/t16 the held-out test slice, --skip 100 --per-task 3).
# Prints P per set (RULER: harness score; LongBench: token F1; MRCR: difflib), their mean and minimum, and the ratio.
# From the repo root: SB_CANDS="a=out/x b=out/y" SB_GPUS=4 bash kvhack/tools/sbench.sh
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 KVH_AGNOSTIC=1
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
# KVH_DATA and SB_DATA2 (a directory holding bench2/ and mrcr/) may be preset on a cluster without internet.
export KVH_DATA=${KVH_DATA:-$(HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as d; print(d('simonjegou/ruler', repo_type='dataset', revision='24adceac8a0e6532936e8d721cd9e9084d2e4686', allow_patterns=['4096/*','8192/*','16384/*']))")}
test -f "$KVH_DATA/4096/test-00000-of-00001.parquet" || { echo "KVH_DATA is wrong"; exit 3; }
export KVH_O=$PWD/out SB_GPUS=${SB_GPUS:-1}
export SB_BASE=${KVH_STORE:?set KVH_STORE}/base/${KVH_REV:0:8}
mkdir -p "$KVH_O" "$SB_BASE"; cd kvhack
[ -n "$SB_DATA2" ] && mkdir -p data && cp -r "$SB_DATA2"/bench2 "$SB_DATA2"/mrcr data/
[ -s data/bench2/bench2-dev.jsonl ] || HF_HUB_OFFLINE=0 python tools/make_bench2.py > $KVH_O/make_bench2.log 2>&1 || { tail -5 $KVH_O/make_bench2.log; exit 4; }
[ -s data/mrcr/mrcr-dev.jsonl ] || HF_HUB_OFFLINE=0 python tools/make_mrcr.py > $KVH_O/make_mrcr.log 2>&1 || { tail -5 $KVH_O/make_mrcr.log; exit 4; }
for c in $SB_CANDS; do
  d=${c#*=}; [ -f "$d/compress.py" ] || { echo "no $d/compress.py"; exit 5; }
  sha256sum "$d"/* | cut -c1-12 | tr '\n' ' '; echo "${c%%=*}"
done
arm() {
  local gpu=$(($1 % SB_GPUS)) set=$2 sol=$4 out=$5 cmd
  case $set in
    r4|r8|r16) cmd="harness.py $sol --skip 2 --per-task 2 --lengths $((1024 * ${set#r}))" ;;
    s4|s8|s16) cmd="harness.py $sol --skip 4 --per-task 2 --lengths $((1024 * ${set#s}))" ;;
    t4|t8|t16) cmd="harness.py $sol --skip 100 --per-task 3 --lengths $((1024 * ${set#t}))" ;;
    lb) cmd="tools/bench2.py --solution $sol --split dev" ;;
    lbv) cmd="tools/bench2.py --solution $sol --split validation" ;;
    lbt) cmd="tools/bench2.py --solution $sol --split test" ;;
    mrcr) cmd="tools/bench2.py --solution $sol --data data/mrcr/mrcr-dev.jsonl" ;;
    mval) cmd="tools/bench2.py --solution $sol --data data/mrcr/mrcr-validation.jsonl" ;;
    mtest) cmd="tools/bench2.py --solution $sol --data data/mrcr/mrcr-test.jsonl --split test" ;;
  esac
  env CUDA_VISIBLE_DEVICES=$gpu timeout ${SB_TIMEOUT:-3000} python $cmd --revision $KVH_REV --out $out.tmp.$$ > $out.log 2>&1
  # a private tmp name: several jobs may fill the same cached identity file at once
  local rc=$?; [ $rc = 0 ] && mv $out.tmp.$$ $out
  echo "$set $3 rc=$rc rows=$(cat $out 2>/dev/null | grep -c .) $(date +%H:%M:%S)"
}
export -f arm
i=0
{
  for s in ${SB_SETS:-r16 mrcr r8 lb r4}; do
    [ -s $SB_BASE/$s.jsonl ] || { echo "$i $s identity solutions/identity.py $SB_BASE/$s.jsonl"; i=$((i + 1)); }
  done
  for s in ${SB_SETS:-r16 mrcr r8 lb r4}; do
    for c in $SB_CANDS; do echo "$i $s ${c%%=*} ${c#*=}/compress.py $KVH_O/${s}_${c%%=*}.jsonl"; i=$((i + 1)); done
  done
} | xargs -P ${SB_PAR:-$((3 * SB_GPUS))} -L 1 bash -c 'arm "$@"' _
# copies of the identity files next to the results, so paired P can be recomputed off the cluster
for s in ${SB_SETS:-r16 mrcr r8 lb r4}; do [ -s $SB_BASE/$s.jsonl ] && cp $SB_BASE/$s.jsonl $KVH_O/base_$s.jsonl; done
python - <<'PY'
import json, os
O, B = os.environ["KVH_O"], os.environ["SB_BASE"]
metric = {"r4": "score", "r8": "score", "r16": "score", "s4": "score", "s8": "score", "s16": "score", "t4": "score", "t8": "score", "t16": "score",
          "lb": "token_f1", "lbv": "token_f1", "lbt": "token_f1", "mrcr": "difflib", "mval": "difflib", "mtest": "difflib"}
group = {"r4": "ruler", "r8": "ruler", "r16": "ruler", "s4": "ruler3", "s8": "ruler3", "s16": "ruler3", "t4": "rtest", "t8": "rtest", "t16": "rtest",
         "lb": "lb", "lbv": "lb", "lbt": "lbt", "mrcr": "mrcr", "mval": "mrcr", "mtest": "mtest"}
load = lambda p: {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}
res = {}
for c in os.environ["SB_CANDS"].split():
    name = c.split("=")[0]
    acc = {}
    for s, m in metric.items():
        base, run = load(f"{B}/{s}.jsonl"), load(f"{O}/{s}_{name}.jsonl")
        if not run or not base:
            continue
        assert all(run[i]["item_hash"] == base[i]["item_hash"] for i in run), f"item mismatch {s}"
        g = acc.setdefault(group[s], [0, 0.0, 0.0, 0, 0, 0.0])
        g[0] += len(run); g[1] += sum(r[m] for r in run.values()); g[2] += sum(base[i][m] for i in run)
        g[3] += sum(r["orig"] for r in run.values()); g[4] += sum(r["nbytes"] for r in run.values())
        g[5] = max(g[5], max(r["t_total"] for r in run.values()))
    row = {k: dict(n=g[0], P=round(100 * g[1] / g[2], 2), ratio=round(g[3] / g[4], 2), max_t=round(g[5], 1))
           for k, g in acc.items()}
    ps = [v["P"] for v in row.values()]
    row["mean_P"], row["min_P"] = (round(sum(ps) / len(ps), 2), min(ps)) if ps else (None, None)
    res[name] = row
    print(name.ljust(16), " ".join(f"{k}: n={v['n']} P={v['P']} x{v['ratio']} t={v['max_t']}" for k, v in row.items()
                                    if isinstance(v, dict)), f"| mean {row['mean_P']} min {row['min_P']}")
json.dump(res, open(f"{O}/sbench.json", "w"), indent=1)
PY
