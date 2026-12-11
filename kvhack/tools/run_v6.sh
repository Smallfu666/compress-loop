#!/bin/bash
# First screening wave for v6, from an existing, approved GPU allocation (no job submission here).
#
# Every group sets every KVH_* switch explicitly and prints the resolved configuration into its own log, so a
# label can never disagree with what ran. Order: identity baseline (unless --baseline is given), one 16k item for
# v5 and for the heaviest v6 group to check the memory peak and that the fused attention kernel was used, then
# all groups with up to --jobs processes. Wall times are invalid when more than one group runs at a time; the
# numbers to read are bytes, P and the kept-slot counts.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

LENGTHS=16384
PER_TASK=4
REVISION=main
JOBS=4
BASE=""
SMOKE=1
DRY=0
LIMIT_GB=30

usage() {
  cat <<'EOF'
usage: bash kvhack/tools/run_v6.sh [--lengths L] [--per-task N] [--revision REV] [--jobs N]
                                   [--baseline FILE] [--no-smoke] [--dry-run]

  --lengths   comma separated context lengths (default 16384)
  --per-task  items per length (default 4)
  --revision  model/tokenizer revision, pin a commit for comparable runs (default main)
  --jobs      groups running at once, needs --jobs x the smoke peak of GPU memory (default 4)
  --baseline  complete dev baseline jsonl; without it the identity run is made here first
  --no-smoke  skip the 16k v5 + heaviest v6 memory check
  --dry-run   print every group's full environment and the commands, run nothing
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --lengths) LENGTHS="$2"; shift 2 ;;
    --per-task) PER_TASK="$2"; shift 2 ;;
    --revision) REVISION="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --baseline) BASE="$2"; shift 2 ;;
    --no-smoke) SMOKE=0; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "run_v6.sh: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -n "$BASE" ] && [ ! -f "$BASE" ]; then
  echo "run_v6.sh: --baseline $BASE does not exist" >&2
  exit 2
fi
if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "run_v6.sh: --jobs must be a positive integer, not $JOBS" >&2
  exit 2
fi
if [ "$JOBS" -gt 1 ]; then
  echo "run_v6.sh: $JOBS groups run at once: wall times and max_t in this wave are invalid" >&2
fi

# Fixed for the whole wave. KVH_MASKMODE and KVH_AGNOSTIC are read by the harness, not the codec.
FIXED=(KVH_CHUNK=2048 KVH_QSUB=1024 KVH_POOL=31 KVH_TAIL=16 KVH_ROTATE=1 KVH_CENTER=1 KVH_LLOYD=1
       KVH_ZIP=1 KVH_STATS=1 KVH_MASKMODE=normal KVH_AGNOSTIC=1)

# name|solution|tiers|scope|score|anchor|denom|prec|ent|rms8
WAVE=(
  "A_v5_layer|v5|0.125:3/2|layer|kvzip|0|full|bf16|huff|0"
  "B_kvzip_layer|v6|0.125:3/2|layer|kvzip|0|full|f32|huff|0"
  "C_kvzipp_layer|v6|0.125:3/2|layer|kvzip+|0|full|f32|huff|0"
  "D_kvzip_global|v6|0.125:3/2|global|kvzip|0|full|f32|huff|0"
  "E_kvzipp_global|v6|0.125:3/2|global|kvzip+|0|full|f32|huff|0"
  "F_E_anchor|v6|0.125:3/2|global|kvzip+|1|full|f32|huff|0"
  "G_E_denom_local|v6|0.125:3/2|global|kvzip+|0|local|f32|huff|0"
  "H_E_lzma_rms8|v6|0.125:3/2|global|kvzip+|0|full|f32|lzma|1"
  "B_t020|v6|0.20:3/2|layer|kvzip|0|full|f32|huff|0"
  "B_t008|v6|0.08:3/2|layer|kvzip|0|full|f32|huff|0"
  "E_t020|v6|0.20:3/2|global|kvzip+|0|full|f32|huff|0"
  "E_t008|v6|0.08:3/2|global|kvzip+|0|full|f32|huff|0"
)

group_env() {  # name -> the environment assignments of that group, one per line
  local spec="$1" name sol tiers scope score anchor denom prec ent rms8
  IFS="|" read -r name sol tiers scope score anchor denom prec ent rms8 <<<"$spec"
  printf '%s\n' "KVH_TIERS=$tiers" "KVH_SCOPE=$scope" "KVH_SCORE=$score" "KVH_ANCHOR=$anchor" \
                "KVH_DENOM=$denom" "KVH_PREC=$prec" "KVH_ENT=$ent" "KVH_RMS8=$rms8" "${FIXED[@]}"
}

group_solution() {
  local spec="$1"
  IFS="|" read -r _ sol _ <<<"$spec"
  echo "kvhack/solutions/$sol.py"
}

harness_cmd() {  # solution out-jsonl [extra args...]
  local sol="$1" out="$2"
  shift 2
  echo "bash kvhack/tools/run.sh $sol --lengths $LENGTHS --per-task $PER_TASK --revision $REVISION --out $out $*"
}

run_group() {  # name spec out-dir
  local name="$1" spec="$2" out="$3" log="$3/$name.log" envs
  mapfile -t envs < <(group_env "$spec")
  {
    echo "# $name  $(group_solution "$spec")"
    echo "# env ${envs[*]}"
    if [ "$JOBS" -gt 1 ]; then echo "# $JOBS groups ran at once: wall time and max_t are invalid"; fi
    echo "# cmd $(harness_cmd "$(group_solution "$spec")" "$out/$name.jsonl" ${BASE:+--baseline "$BASE"})"
  } >"$log"
  if env "${envs[@]}" bash kvhack/tools/run.sh "$(group_solution "$spec")" --lengths "$LENGTHS" \
       --per-task "$PER_TASK" --revision "$REVISION" --out "$out/$name.jsonl" ${BASE:+--baseline "$BASE"} \
       >>"$log" 2>&1; then
    echo ok >"$out/$name.status"
  else
    echo fail >"$out/$name.status"
  fi
}

if [ "$DRY" = 1 ]; then
  echo "out: results/v6/<run>/   lengths=$LENGTHS per-task=$PER_TASK revision=$REVISION jobs=$JOBS"
  echo "baseline: ${BASE:-<identity run made here first>}"
  echo "smoke: $([ "$SMOKE" = 1 ] && echo "1 x $LENGTHS item for v5 and for H_E_lzma_rms8, abort above ${LIMIT_GB} GB" || echo off)"
  echo
  if [ -z "$BASE" ]; then
    echo "identity"
    group_env "${WAVE[0]}" | sed 's/^/  /'
    echo "  cmd $(harness_cmd kvhack/solutions/v5.py "results/v6/<run>/identity.jsonl")"
    echo
  fi
  for spec in "${WAVE[@]}"; do
    IFS="|" read -r name _ <<<"$spec"
    echo "$name"
    group_env "$spec" | sed 's/^/  /'
    echo "  cmd $(harness_cmd "$(group_solution "$spec")" "results/v6/<run>/$name.jsonl" ${BASE:+--baseline "$BASE"})"
    echo
  done
  exit 0
fi

OUT="results/v6/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
echo "run_v6.sh: writing to $OUT"

summary_field() {  # log-file field -> value of the last SUMMARY line (one JSON object)
  grep '^SUMMARY' "$1" 2>/dev/null | tail -1 | sed 's/^SUMMARY //' |
    "${KVH_PYTHON:-python3}" -c 'import json, sys; print(json.load(sys.stdin).get(sys.argv[1], ""))' "$2"
}

EXTERNAL=0
if [ -n "$BASE" ]; then EXTERNAL=1; fi
if [ -z "$BASE" ]; then
  echo "== identity baseline"
  env $(group_env "${WAVE[0]}") bash kvhack/tools/run.sh kvhack/solutions/v5.py --lengths "$LENGTHS" \
      --per-task "$PER_TASK" --revision "$REVISION" --out "$OUT/identity.jsonl" >"$OUT/identity.log" 2>&1
  BASE="$OUT/identity.jsonl"
  echo "   $(summary_field "$OUT/identity.log" performance) P  $(summary_field "$OUT/identity.log" coverage)"
fi

if [ "$SMOKE" = 1 ]; then
  echo "== smoke: 1 x $LENGTHS item, aborting above ${LIMIT_GB} GB or on the attention fallback"
  for spec in "${WAVE[0]}" "H_E_lzma_rms8|v6|0.125:3/2|global|kvzip+|0|full|f32|lzma|1"; do
    IFS="|" read -r name _ <<<"$spec"
    mapfile -t envs < <(group_env "$spec")
    env "${envs[@]}" bash kvhack/tools/run.sh "$(group_solution "$spec")" --lengths "$LENGTHS" --per-task 1 \
        --revision "$REVISION" --out "$OUT/smoke-$name.jsonl" --baseline "$BASE" >"$OUT/smoke-$name.log" 2>&1 || {
      echo "smoke $name failed, see $OUT/smoke-$name.log" >&2; exit 1; }
    peak="$(grep -o 'reserved=[0-9.]*' "$OUT/smoke-$name.log" | tail -1 | cut -d= -f2)"
    fb="$(grep -o 'fallback=[0-9]*' "$OUT/smoke-$name.log" | tail -1 | cut -d= -f2)"
    alloc="$(summary_field "$OUT/smoke-$name.log" peak_gb)"
    echo "   $name max_t=$(summary_field "$OUT/smoke-$name.log" max_t) allocated=${alloc:-?}GB" \
         "reserved=${peak:-?}GB fallback=${fb:-n/a}"
    if [ -n "$fb" ] && [ "$fb" != 0 ]; then
      echo "smoke $name used the chunked attention fallback: stop, the fused kernel is not available" >&2
      exit 1
    fi
    if [ -n "$alloc" ] && awk "BEGIN{exit !($alloc > $LIMIT_GB)}"; then
      echo "smoke $name allocated ${alloc} GB > ${LIMIT_GB} GB: stop" >&2
      exit 1
    fi
    case "$(group_solution "$spec")" in
      *v6.py) grep -q '^v6 config ' "$OUT/smoke-$name.log" ||
                { echo "smoke $name printed no resolved configuration" >&2; exit 1; } ;;
    esac
  done
fi

echo "== groups, $JOBS at a time"
running=0
for spec in "${WAVE[@]}"; do
  IFS="|" read -r name _ <<<"$spec"
  run_group "$name" "$spec" "$OUT" &
  running=$((running + 1))
  if [ "$running" -ge "$JOBS" ]; then
    wait -n || true
    running=$((running - 1))
  fi
done
wait || true

fail=0
for spec in "${WAVE[@]}"; do
  IFS="|" read -r name _ <<<"$spec"
  if [ "$(cat "$OUT/$name.status" 2>/dev/null)" != ok ]; then
    echo "group $name failed, tail of $OUT/$name.log:" >&2
    tail -5 "$OUT/$name.log" >&2 || true
    fail=1
  fi
done
[ "$fail" = 0 ] || exit 1

echo "== compare (times invalid: $JOBS groups at once)"
runs=()
for spec in "${WAVE[@]}"; do
  IFS="|" read -r name _ <<<"$spec"
  runs+=("$OUT/$name.jsonl")
done
# an external baseline is a complete dev run while this wave is a subset of it, so label the comparison PARTIAL
cmp=("${KVH_PYTHON:-python3}" kvhack/tools/compare.py "$BASE")
if [ "$EXTERNAL" = 1 ]; then cmp+=(--partial); fi
"${cmp[@]}" "${runs[@]}" | tee "$OUT/compare.txt"
echo "run_v6.sh: done, see $OUT"
