#!/bin/bash
# r12a: stack the two cheapest ratio sources -- keep .12 at step 2.1/2.0 (arm a) against the known keep .12 /
# step 2.0-1.9 control (arm b), both inside one job so the comparison is paired.
# Sets: RULER s16 --skip 2 --per-task 2 = 26 items (66% of the board weight) and MRCR dev = 24 items (14%).
# LongBench does not fit this allocation and is left to the controller; nothing here claims an LB number.
# SB_PAR=2 makes both arms of a set run together, so a job cut at the wall is still a paired comparison.
set -x
cd "$(dirname "$0")/.." || exit 3   # kvhack/
export KVH_STORE=${KVH_STORE:-/work/$USER/.cache/kvh-lowrank}
export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
export KVH_AGNOSTIC=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
VENV=${KVH_VENV:-/work/$USER/ds/r4b/venv}
export PATH="$VENV/bin:$PATH" KVH_PYTHON="$VENV/bin/python"

"$KVH_PYTHON" -V || exit 4
"$KVH_PYTHON" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" || exit 4
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || exit 4

export KVH_DATA=${KVH_DATA:-$(ls -d /work/$USER/.cache/huggingface/hub/datasets--simonjegou--ruler/snapshots/*/ 2>/dev/null | head -1)}
test -f "$KVH_DATA/16384/test-00000-of-00001.parquet" || { echo "KVH_DATA wrong: $KVH_DATA"; exit 5; }
BASE=$KVH_STORE/base/${KVH_REV:0:8}
for s in r16 mrcr; do test -f "$BASE/$s.jsonl" || { echo "no cached identity $s at $BASE"; exit 5; }; done

# bench2 / MRCR item files: reuse a copy another job already built (the compute node has no network)
export SB_DATA2=${SB_DATA2:-/work/$USER/compress-loop/378ad1a83615-1212121534-3539132/kvhack/data}
ls "$SB_DATA2/bench2/bench2-dev.jsonl" "$SB_DATA2/mrcr/mrcr-dev.jsonl" >/dev/null || { echo "SB_DATA2 wrong: $SB_DATA2"; exit 5; }

for arm in r12a_a r12a_b; do
  [ -f "out/$arm/compress.py" ] || { echo "missing out/$arm/compress.py"; exit 6; }
  [ -f "out/$arm/assets.pt" ] || { echo "missing out/$arm/assets.pt"; exit 6; }
done

cd ..
export SB_SETS="r16 mrcr" SB_CANDS="r12a_b=out/r12a_b r12a_a=out/r12a_a" SB_GPUS=1 SB_PAR=2
timeout ${R12A_TIMEOUT:-780} bash kvhack/tools/sbench.sh
echo "sbench rc=$? $(date +%H:%M:%S)"

# sbench writes its shards to $PWD/out (KVH_O is set before it cd's into kvhack/), and moves a shard only when it
# exits 0; salvage a shard cut by the wall so its finished items still count
for f in out/*.jsonl.tmp.*; do
  [ -s "$f" ] && mv "$f" "${f%.jsonl.tmp.*}.partial.jsonl" && echo "salvaged $f"
done

"$KVH_PYTHON" - "$BASE" <<'PYEOF'
import glob, json, os, sys
base_dir = sys.argv[1]
metric = {"r16": "score", "mrcr": "difflib"}
load = lambda p: {r["id"]: r for r in map(json.loads, open(p))}
for set_ in ("r16", "mrcr"):
    b = load(f"{base_dir}/{set_}.jsonl")
    runs = {}
    for arm in ("r12a_a", "r12a_b"):
        for suffix in ("", ".partial"):
            p = f"out/{set_}_{arm}.jsonl{suffix}"
            if os.path.exists(p):
                runs[arm + suffix] = load(p)
                break
    for name, run in runs.items():
        ids = [i for i in run if i in b]
        P = 100 * sum(run[i][metric[set_]] for i in ids) / sum(b[i][metric[set_]] for i in ids)
        ratio = sum(run[i]["orig"] for i in ids) / sum(run[i]["nbytes"] for i in ids)
        print(f"{set_:5s} {name:16s} n={len(ids):3d} P={P:6.2f} ratio={ratio:7.2f}x "
              f"max_t={max(run[i]['t_total'] for i in ids):.1f}s")
    a = next((v for k, v in runs.items() if k.startswith("r12a_a")), None)
    c = next((v for k, v in runs.items() if k.startswith("r12a_b")), None)
    if a and c:
        ids = sorted(set(a) & set(c))
        d = [a[i][metric[set_]] - c[i][metric[set_]] for i in ids]
        better = sum(1 for x in d if x > 1e-9)
        worse = sum(1 for x in d if x < -1e-9)
        print(f"{set_:5s} a - b on {len(ids)} items: {100*sum(d)/sum(b[i][metric[set_]] for i in ids):+.2f} P  "
              f"better={better} worse={worse} equal={len(d)-better-worse}")
        for i in ids:
            if abs(a[i][metric[set_]] - c[i][metric[set_]]) > 1e-9:
                print(f"  {i:34s} b={c[i][metric[set_]]:.3f} a={a[i][metric[set_]]:.3f}")
PYEOF
