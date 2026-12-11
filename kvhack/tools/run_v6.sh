#!/bin/bash
# Wave 1 arms for v6, from an existing, approved GPU allocation (no job submission here).
#
# Every arm sets every KVH_* switch explicitly and v6 prints the resolved configuration into that arm's log, so
# a label can never disagree with what ran. Results land in ${KVH_OUT:-<repo>/out}/v6/<time>/, which is what
# `./x gpu` pulls back. tools/run.sh cd's into kvhack/, so every path handed to it here is absolute, and the
# interpreter comes from KVH_PYTHON (the GPU container has no venv: it is `python` there).
#
# Pairing: each arm is compared with v5 item by item (the same ids, so the same tasks and lengths). A task whose
# scores are all 0 or 1 is counted by flips: better = score above v5, worse = below, net = better - worse. Any
# other task is judged by mean_delta = mean(score - score_v5) over its items, because a graded score has no
# "flipped" event. Both are printed per task and in total.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # kvhack/tools
KVH="$(cd "$HERE/.." && pwd)"                          # kvhack
ROOT="$(cd "$KVH/.." && pwd)"                          # repo root
cd "$ROOT"

KEEP=0.125
POOL=31
SKIP=0
LENGTHS="4096,8192,16384"
PER_TASK=2
TASKS=""
JOBS=1
REVISION=main
BASE=""
REF_FILE=""
ARMS=""
MODE=run
DRY=0
OUT_ROOT="${KVH_OUT:-$ROOT/out}"

ALL_ARMS="v5 kvzip-layer kvzipp-layer kvzip-global kvzipp-global anchor local"
BYTES_ARMS="bytes-huff bytes-lzma"

usage() {
  cat <<'EOF'
usage: bash kvhack/tools/run_v6.sh [--keep F] [--pool N] [--arms a,b,...] [--skip N]
                                   [--lengths L] [--per-task N] [--tasks a,b] [--jobs N]
                                   [--revision REV] [--baseline FILE] [--ref FILE] [--smoke] [--bytes-only]
                                   [--dry-run]

  --keep      tier 0 fraction at K3/V2 (default 0.125); the stress keep comes from card 0
  --pool      score pooling window, odd (default 31)
  --arms      subset of: v5 kvzip-layer kvzipp-layer kvzip-global kvzipp-global anchor local
              (default all; v5 is the pairing reference and is run when it is not listed and no --ref)
  --skip      harness --skip offset (0 for the first 78 dev items, 2 to replicate)
  --lengths   comma separated lengths (default 4096,8192,16384: 78 items with --per-task 2)
  --per-task  items per task and length (default 2)
  --tasks     comma separated task names (default all 13)
  --jobs      arms running at once (default 1: at more than one the times are invalid)
  --baseline  uncompressed identity jsonl, handed to the harness so the report can print P
  --ref       v5 jsonl used as the pairing reference; the v5 arm is then not run
  --smoke     two arms (v5, kvzipp-global), 2 tasks, per-task 1, 4096 only, full flow incl. pairing
  --bytes-only  bytes-only mode (card 5): 12 items, nbytes and codec seconds only, huff vs lzma+rms8
  --dry-run   print every arm's full environment and command, run nothing
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --keep) KEEP="$2"; shift 2 ;;
    --pool) POOL="$2"; shift 2 ;;
    --arms) ARMS="$2"; shift 2 ;;
    --skip) SKIP="$2"; shift 2 ;;
    --lengths) LENGTHS="$2"; shift 2 ;;
    --per-task) PER_TASK="$2"; shift 2 ;;
    --tasks) TASKS="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --revision) REVISION="$2"; shift 2 ;;
    --baseline) BASE="$2"; shift 2 ;;
    --ref) REF_FILE="$2"; shift 2 ;;
    --smoke) MODE=smoke; shift ;;
    --bytes-only) MODE=bytes; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "run_v6.sh: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if ! [[ "$KEEP" =~ ^(0\.[0-9]+|1(\.0+)?)$ ]] || ! awk "BEGIN{exit !($KEEP > 0 && $KEEP <= 1)}"; then
  echo "run_v6.sh: --keep must be a fraction in (0, 1], not $KEEP" >&2
  exit 2
fi
if ! [[ "$POOL" =~ ^[1-9][0-9]*$ ]] || [ $((POOL % 2)) -eq 0 ]; then
  echo "run_v6.sh: --pool must be a positive odd integer, not $POOL" >&2
  exit 2
fi
if ! [[ "$SKIP" =~ ^[0-9]+$ ]] || ! [[ "$PER_TASK" =~ ^[1-9][0-9]*$ ]] || ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "run_v6.sh: --skip must be >= 0 and --per-task/--jobs positive" >&2
  exit 2
fi
if [ -n "$BASE" ] && [ ! -f "$BASE" ]; then
  echo "run_v6.sh: --baseline $BASE does not exist" >&2
  exit 2
fi
if [ -n "$REF_FILE" ] && [ ! -f "$REF_FILE" ]; then
  echo "run_v6.sh: --ref $REF_FILE does not exist" >&2
  exit 2
fi
if [ -z "${KVH_PYTHON:-}" ]; then
  echo "run_v6.sh: set KVH_PYTHON to the interpreter that has torch (in the GPU container: python)" >&2
  exit 2
fi
PY="$KVH_PYTHON"
if [ "$JOBS" -gt 1 ]; then
  echo "run_v6.sh: $JOBS arms run at once: the times in this wave are invalid" >&2
fi

# Card rules: the smoke is two configs, per-task 1, and its results must land in repo-root out/.
if [ "$MODE" = smoke ]; then
  ARMS="v5 kvzipp-global"
  PER_TASK=1
  LENGTHS=4096
  TASKS="niah_single_1,niah_single_2"
fi
if [ "$MODE" = bytes ]; then
  ARMS="$BYTES_ARMS"
  PER_TASK=1
  LENGTHS="4096,8192,16384"
  TASKS="niah_single_1,niah_multikey_1,vt,fwe"  # 4 tasks x 3 lengths = 12 items
fi
if [ -z "$ARMS" ]; then
  ARMS="$ALL_ARMS"
fi
if [ -z "$TASKS" ] && [ "$MODE" = bytes ]; then
  TASKS="niah_single_1,niah_multikey_1,vt,fwe"
fi

arm_spec() {  # arm -> solution|scope|score|anchor|denom|prec|ent|rms8, empty when unknown
  case "$1" in
    v5)              echo "v5|layer|kvzip|0|full|bf16|huff|0" ;;
    kvzip-layer)     echo "v6|layer|kvzip|0|full|f32|huff|0" ;;
    kvzipp-layer)    echo "v6|layer|kvzip+|0|full|f32|huff|0" ;;
    kvzip-global)    echo "v6|global|kvzip|0|full|f32|huff|0" ;;
    kvzipp-global)   echo "v6|global|kvzip+|0|full|f32|huff|0" ;;
    anchor)          echo "v6|global|kvzip+|1|full|f32|huff|0" ;;
    local)           echo "v6|global|kvzip+|0|local|f32|huff|0" ;;
    bytes-huff)      echo "v6|global|kvzip+|0|full|f32|huff|0" ;;
    bytes-lzma)      echo "v6|global|kvzip+|0|full|f32|lzma|1" ;;
    *)               echo "" ;;
  esac
}

arm_env() {  # arm -> KVH_* assignments, one per line
  local spec sol scope score anchor denom prec ent rms8
  spec="$(arm_spec "$1")"
  if [ -z "$spec" ]; then
    echo "run_v6.sh: unknown arm: $1" >&2
    return 2
  fi
  IFS="|" read -r sol scope score anchor denom prec ent rms8 <<<"$spec"
  printf '%s\n' "KVH_TIERS=$KEEP:3/2" "KVH_SCOPE=$scope" "KVH_SCORE=$score" "KVH_ANCHOR=$anchor" \
                "KVH_DENOM=$denom" "KVH_PREC=$prec" "KVH_ENT=$ent" "KVH_RMS8=$rms8" \
                "KVH_CHUNK=2048" "KVH_QSUB=1024" "KVH_POOL=$POOL" "KVH_TAIL=16" "KVH_ROTATE=1" \
                "KVH_CENTER=1" "KVH_LLOYD=1" "KVH_ZIP=1" "KVH_STATS=1" \
                "KVH_MASKMODE=normal" "KVH_AGNOSTIC=1" \
                "KVH_FWD=0" "KVH_AGG=mean" "KVH_LOOKMIX=max"  # v5's own defaults; v6 ignores these
}

arm_solution() {  # arm -> absolute solution path
  local sol
  IFS="|" read -r sol _ <<<"$(arm_spec "$1")"
  echo "$KVH/solutions/$sol.py"
}

# R1: nothing is inherited. Every KVH_* is dropped here and set explicitly per arm; only the path-like ones
# (KVH_DATA, KVH_PYTHON, KVH_ROOT, KVH_OUT) survive, so a switch left over from an earlier shell cannot move an
# arm's label away from what it runs.
CLEAN=()
for var in $(compgen -e); do
  case "$var" in
    KVH_DATA|KVH_PYTHON|KVH_ROOT|KVH_OUT) ;;
    KVH_*) CLEAN+=(-u "$var") ;;
  esac
done

ARMS="${ARMS//,/ }"
for arm in $ARMS; do
  if [ -z "$(arm_spec "$arm")" ]; then
    echo "run_v6.sh: unknown arm: $arm (choose from: $ALL_ARMS $BYTES_ARMS)" >&2
    exit 2
  fi
done

arm_cmd() {  # arm out-jsonl [--baseline FILE]
  local args=(--lengths "$LENGTHS" --per-task "$PER_TASK" --skip "$SKIP" --revision "$REVISION")
  [ -z "$TASKS" ] || args+=(--tasks "$TASKS")
  [ -z "$BASE" ] || args+=(--baseline "$BASE")
  echo "bash $HERE/run.sh $(arm_solution "$1") ${args[*]} --out $2"
}

# ---- dry run ------------------------------------------------------------------------------------------
if [ "$DRY" = 1 ]; then
  echo "mode=$MODE keep=$KEEP pool=$POOL skip=$SKIP lengths=$LENGTHS per-task=$PER_TASK tasks=${TASKS:-all}"
  echo "jobs=$JOBS revision=$REVISION python=$PY"
  echo "out: $OUT_ROOT/v6/<run>/"
  echo "reference: ${REF_FILE:-the v5 arm}"
  echo "identity: ${BASE:-none (no P)}"
  for arm in $ARMS; do
    echo
    echo "$arm  $(arm_solution "$arm")"
    arm_env "$arm" | sed 's/^/  /'
    echo "  cmd $(arm_cmd "$arm" "$OUT_ROOT/v6/<run>/$arm.jsonl")"
  done
  exit 0
fi

OUT="$OUT_ROOT/v6/$(date +%Y%m%d-%H%M%S)-$$"  # pid: two runs in the same second must not share a dir
mkdir -p "$OUT"
echo "run_v6.sh: mode=$MODE keep=$KEEP pool=$POOL skip=$SKIP lengths=$LENGTHS per-task=$PER_TASK"
echo "run_v6.sh: writing to $OUT"

# R2: --ref fixes the pairing reference, so the v5 arm is not needed; otherwise v5 runs and is the reference.
if [ -n "$REF_FILE" ]; then
  kept=""
  for arm in $ARMS; do
    [ "$arm" = v5 ] || kept="$kept $arm"
  done
  ARMS="${kept# }"
  if [ -z "$ARMS" ]; then
    echo "run_v6.sh: --ref $REF_FILE given and no arm left to run" >&2
    exit 2
  fi
elif [ "$MODE" = run ] && [[ " $ARMS " != *" v5 "* ]]; then
  echo "run_v6.sh: adding the v5 reference arm" >&2
  ARMS="v5 $ARMS"
fi

run_arm() {  # arm out-dir
  local arm="$1" out="$2" log="$2/$1.log" envs
  mapfile -t envs < <(arm_env "$arm")
  {
    echo "# arm $arm  $(arm_solution "$arm")"
    echo "# env ${envs[*]}"
    [ "$JOBS" -le 1 ] || echo "# $JOBS arms ran at once: the times in this file are invalid"
    echo "# cmd $(arm_cmd "$arm" "$out/$arm.jsonl")"
  } >"$log"
  local args=(--lengths "$LENGTHS" --per-task "$PER_TASK" --skip "$SKIP" --revision "$REVISION"
              --out "$out/$arm.jsonl")
  [ -z "$TASKS" ] || args+=(--tasks "$TASKS")
  [ -z "$BASE" ] || args+=(--baseline "$BASE")
  if env "${CLEAN[@]}" "${envs[@]}" KVH_PYTHON="$PY" bash "$HERE/run.sh" "$(arm_solution "$arm")" "${args[@]}" \
       >>"$log" 2>&1; then
    echo ok >"$out/$arm.status"
  else
    echo fail >"$out/$arm.status"
  fi
  # global arms log the kept count of every layer, taken from the artifact's per-tier counts
  if grep -q '^v6 kept ' "$log"; then
    awk '/^v6 kept /{n++; split($3, a, ","); for (i in a) s[i] += a[i]}
         END{if (n) {printf "# kept-per-layer mean over %d items:", n;
                     for (i = 1; i <= length(a); i++) printf " %d", s[i] / n; print ""}}' "$log" >>"$log"
  fi
}

running=0
for arm in $ARMS; do
  run_arm "$arm" "$OUT" &
  running=$((running + 1))
  if [ "$running" -ge "$JOBS" ]; then
    wait -n || true
    running=$((running - 1))
  fi
done
wait || true

fail=0
for arm in $ARMS; do
  if [ "$(cat "$OUT/$arm.status" 2>/dev/null)" != ok ]; then
    echo "arm $arm failed, tail of $OUT/$arm.log:" >&2
    tail -5 "$OUT/$arm.log" >&2 || true
    fail=1
  fi
done
[ "$fail" = 0 ] || exit 1

if [ -n "$REF_FILE" ]; then
  REF="$REF_FILE"
else
  REF="$OUT/v5.jsonl"
fi

if [ "$MODE" = bytes ]; then
  echo "== bytes only: nbytes and codec seconds, answers ignored (card 5)"
  "$PY" - "$OUT" $ARMS <<'EOF' | tee "$OUT/bytes.txt"
import json, sys
out, arms = sys.argv[1], sys.argv[2:]
def load(name):
    with open(f"{out}/{name}.jsonl") as f:
        return [json.loads(line) for line in f]
rows = {a: load(a) for a in arms}
base = arms[0]
print("# the harness still decodes an answer; these numbers ignore it (card 5 wants nbytes and codec seconds)")
print("# budget = 4 x max(t_total) + mean(t_compress + t_decompress); card rule: <= 50 at 16k")
print(f"{'arm':12s} {'items':>5s} {'nbytes':>10s} {'delta%':>7s} {'t_comp':>7s} {'t_decomp':>8s} {'max_t':>6s} {'budget':>7s}")
for a in arms:
    r = rows[a]
    nb = sum(x["nbytes"] for x in r)
    nb0 = sum(x["nbytes"] for x in rows[base])
    tc = sum(x["t_compress"] for x in r) / len(r)
    td = sum(x["t_decompress"] for x in r) / len(r)
    mt = max(x["t_total"] for x in r)
    print(f"{a:12s} {len(r):5d} {nb:10d} {100 * (nb - nb0) / nb0:+7.2f} {tc:7.2f} {td:8.2f} {mt:6.2f} "
          f"{4 * mt + tc + td:7.2f}")
for a in arms[1:]:
    ids = {x["id"]: x for x in rows[base]}
    worse = [x["id"] for x in rows[a] if x["nbytes"] > ids[x["id"]]["nbytes"]]
    print(f"# {a}: {len(worse)} of {len(rows[a])} items are larger than {base}")
EOF
else
  echo "== paired against $(basename "$REF"), per task"
  "$PY" - "$OUT" "$KVH" "$REF" "$BASE" $ARMS <<'EOF' | tee "$OUT/pair.txt"
import sys
from collections import defaultdict

out, kvh, ref_path, base_path, arms = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
sys.path.insert(0, kvh)
from tools.compare import baseline_reference, load_rows, match_rows

ref = {r["id"]: r for r in load_rows(ref_path)}
base_rows = load_rows(base_path) if base_path else None
print(f"# reference {ref_path.rsplit('/', 1)[-1]} ({len(ref)} items), "
      + (f"identity {base_path.rsplit('/', 1)[-1]} ({len(base_rows)} items)" if base_rows else "no identity: no P"))
print("# delta = score(arm) - score(reference), paired on the same item ids; item_hash, protocol and the item set")
print("# are checked with tools/compare.py before any number is printed")
print("# a task whose scores are all 0 or 1 is counted by flips: better = delta > 0, worse = delta < 0,")
print("# net = better - worse; any other task is judged by mean_delta = mean(delta), and its flips are")
print("# printed only for reference because a graded score has no single flip event")
head = f"{'arm':15s} {'task':17s} {'n':>3s} {'better':>6s} {'worse':>5s} {'net':>4s} {'mean_delta':>10s} {'kind':>8s}"
print(head)
totals = {}
for arm in arms:
    rows = load_rows(f"{out}/{arm}.jsonl")
    _, run = match_rows(list(ref.values()), rows, partial=True)
    p, coverage = None, ""
    if base_rows is not None:
        scores, coverage = baseline_reference(base_rows, rows, partial=True)
        p = 100 * sum(r["score"] for r in rows) / sum(scores.values())
    per = defaultdict(list)
    for i, r in run.items():  # match_rows returns the checked rows keyed by id
        per[r["task"]].append((r["score"], ref[i]["score"]))
    agg = [0, 0, 0.0, 0]
    for task in sorted(per):
        pairs = per[task]
        binary = all(abs(s) < 1e-9 or abs(s - 1) < 1e-9 for pair in pairs for s in pair)
        better = sum(1 for a, b in pairs if a - b > 1e-9)
        worse = sum(1 for a, b in pairs if a - b < -1e-9)
        mean = sum(a - b for a, b in pairs) / len(pairs)
        print(f"{arm:15s} {task:17s} {len(pairs):3d} {better:6d} {worse:5d} {better - worse:+4d} "
              f"{mean:+10.3f} {'0/1' if binary else 'graded':>8s}")
        if binary:
            agg[0] += better
            agg[1] += worse
            agg[3] += len(pairs)
        else:
            agg[2] += mean * len(pairs)
    totals[arm] = (agg, p, coverage, len(run))
print()
print(f"{'arm':15s} {'n':>3s} {'better':>6s} {'worse':>5s} {'net':>4s} {'binary_n':>8s} {'graded_delta':>12s} "
      f"{'P':>6s} {'coverage':>14s}")
for arm in arms:
    (better, worse, gsum, bn), p, coverage, n = totals[arm]
    print(f"{arm:15s} {n:3d} {better:6d} {worse:5d} {better - worse:+4d} {bn:8d} {gsum:+12.3f} "
          f"{'' if p is None else f'{p:6.2f}'} {coverage:>14s}")
print(f"# net counts the 0/1 tasks only ({totals[arms[0]][0][3]} of {totals[arms[0]][3]} items); graded_delta is "
      f"the score difference summed over the graded items; P is 100 x sum(score) / sum(identity score)")
EOF
fi
# M1: the fused kernel takes bf16 q/k and returns an fp32 LSE, while the chunked fallback can do the matmul in
# float32. Compare the tier each slot lands in on one real item of the same model revision, and fail the smoke if
# the two paths disagree. It runs after the arms so the revision it loads can be checked against their protocol.
if [ "$MODE" = smoke ]; then
  echo "== LSE check: fused-kernel LSE vs chunked fallback on one $LENGTHS item"
  mapfile -t envs < <(arm_env kvzipp-global)
  set +e  # the check decides on its own exit code, reported below
  ( cd "$KVH" && env "${CLEAN[@]}" "${envs[@]}" KVH_PYTHON="$PY" HF_HUB_OFFLINE=1 "$PY" - \
      "$LENGTHS" "$PER_TASK" "$SKIP" "${TASKS:-}" "$KVH/solutions/v6.py" "$REVISION" "$OUT/kvzipp-global.jsonl" <<'EOF'
import json
import sys

lengths, per_task, skip, tasks, sol = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
revision, arm_jsonl = sys.argv[6], sys.argv[7]
try:
    import torch
    import harness
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
except Exception as exc:  # no torch or no data on this host: the flow is still exercised
    print(f"# skipped: {exc}")
    sys.exit(0)
if not torch.cuda.is_available():
    print("# skipped: no CUDA")
    sys.exit(0)

items = harness.load_items([int(x) for x in lengths.split(",")], per_task, "kvh", skip)
if tasks:
    items = [it for it in items if it["task"] in tasks.split(",")]
item = items[0]
tok = AutoTokenizer.from_pretrained(harness.MODEL, revision=revision)
model = AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=revision, dtype=torch.bfloat16,
                                             device_map="cuda", attn_implementation="kvh").eval()
commit = getattr(model.config, "_commit_hash", None) or revision
with open(arm_jsonl) as f:
    protocol = json.loads(f.readline())["protocol"]
arm_rev = protocol.rsplit("@", 1)[-1]
print(f"# model={harness.MODEL} revision={revision} commit={commit} arms={arm_rev}")
if arm_rev != commit:
    print(f"# the arms ran {arm_rev} but this check loaded {commit}")
    sys.exit(1)

sep = "\u2063KVHSPLIT\u2063"
msgs = [{"role": "user", "content": item["context"] + sep + item["question"]}]
pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False).split(sep)[0]
ctx = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
harness.ST.update(mode="prefill", W=64, queries={}, masks={})
cache = DynamicCache()
with torch.no_grad():
    model(input_ids=ctx, past_key_values=cache, use_cache=True, logits_to_keep=1)
kv = [(layer.keys, layer.values) for layer in cache.layers]
info = {"input_ids": ctx, "context_length": ctx.shape[1], "query_window": 64}

import importlib.util
spec = importlib.util.spec_from_file_location("v6check", sol)
mod = importlib.util.module_from_spec(spec)  # load_solution does not register the module, keep the handle
spec.loader.exec_module(mod)
torch.manual_seed(0)
comp = mod.KVCompressor(model, tok)
S_flash = comp.recon_scores(kv, info)
real = torch.ops.aten._scaled_dot_product_flash_attention
def boom(*a, **k):
    raise RuntimeError("forced fallback")
torch.ops.aten._scaled_dot_product_flash_attention = boom
S_fb = comp.recon_scores(kv, info)
torch.ops.aten._scaled_dot_product_flash_attention = real

def tier(S):
    S = S.clone()
    n = S.shape[2]
    if mod.POOL > 1:
        S = torch.nn.functional.max_pool1d(S, mod.POOL, 1, mod.POOL // 2)
    S[:, :, :mod.SINK] = float("inf")
    S[:, :, n - mod.TAIL:] = float("inf")
    unit = {"head": n, "layer": S.shape[1] * n, "global": S.numel()}[mod.SCOPE]
    flat = S.reshape(-1, unit)
    order = flat.argsort(1, descending=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(unit, device=S.device).expand_as(order))
    ranks = ranks.view_as(S)
    edges = mod.tier_edges(unit, n)
    out = torch.full_like(ranks, -1)
    for j in range(len(mod.TIERS)):
        out[(ranks >= edges[j]) & (ranks < edges[j + 1])] = j
    return out

t_flash, t_fb = tier(S_flash), tier(S_fb)
diff = int((t_flash != t_fb).sum())
total = t_flash.numel()
print(f"# item={item['id']} task={item['task']} n={ctx.shape[1]} slots={total} flash={int((t_flash >= 0).sum())} "
      f"fallback={int((t_fb >= 0).sum())}")
print(f"v6 lse tier_diff={diff} frac={diff / total:.5f} score_max_abs={float((S_flash - S_fb).abs().max()):.3e}")
sys.exit(1 if diff / total > 0.01 else 0)
EOF
  ) 2>&1 | tee "$OUT/lse.txt"
  rc=${PIPESTATUS[0]}
  set -e
  if [ "$rc" != 0 ]; then
    echo "LSE check failed: the fused and chunked LSE pick different tiers on more than 1% of the slots" >&2
    exit 1
  fi
fi
echo "run_v6.sh: done, see $OUT"
