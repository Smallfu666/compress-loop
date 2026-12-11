#!/bin/bash
# Score/scope/anchor sweep for solutions/v6.py against identity and v5. Runs inside an existing GPU allocation
# and submits no job: it calls harness.py once per configuration and then tools/compare.py over the whole set.
#
# Environment: KVH_PYTHON (GPU venv python), KVH_DATA (ruler parquet root), HF_HOME; see README.md.
#   tools/run_v6.sh [--lengths 4096,8192,16384] [--per-task 2] [--revision main] [--dry-run]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${KVH_ROOT:-$HERE}"
cd "$ROOT"

LENGTHS="4096,8192,16384"
PER_TASK=2
REVISION="main"
DRY=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --lengths) LENGTHS="${2:?--lengths needs a value}"; shift 2 ;;
        --per-task) PER_TASK="${2:?--per-task needs a value}"; shift 2 ;;
        --revision) REVISION="${2:?--revision needs a value}"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,6p' "$HERE/tools/run_v6.sh"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
OUT="$ROOT/results/v6/$RUN"
[ "$DRY" = 1 ] || mkdir -p "$OUT"
BASE=""
echo "run $RUN -> $OUT"

harness() {  # harness <name> <solution> [ENV=VAL ...]
    local name="$1" sol="$2"; shift 2
    local args=("$sol" --lengths "$LENGTHS" --per-task "$PER_TASK" --revision "$REVISION" --out "$OUT/$name.jsonl")
    [ -z "$BASE" ] || args+=(--baseline "$BASE")
    if [ "$DRY" = 1 ]; then
        printf '%s\n' "env $* bash tools/run.sh ${args[*]}"
        return 0
    fi
    if ! env "$@" bash "$ROOT/tools/run.sh" "${args[@]}" > "$OUT/$name.log" 2>&1; then
        echo "FAILED: $name; see $OUT/$name.log" >&2
        return 1
    fi
    grep -E '^SUMMARY' "$OUT/$name.log" | tail -n 1 | cut -c1-220 || echo "no SUMMARY in $OUT/$name.log"
}

# The uncompressed run on these items is the denominator of P and the item-identity reference of every other run.
harness base-identity solutions/identity.py
BASE="$OUT/base-identity.jsonl"

for TIERS in 0.20:3/2 0.125:3/2 0.08:3/2; do
    tag="${TIERS//[:\/.]/_}"
    # v5 is the reference codec: kvzip scoring, one budget per layer, no anchor.
    harness "v5-layer-t$tag" solutions/v5.py KVH_TIERS="$TIERS" KVH_SCOPE=layer
    for SCORE in kvzip kvzip+; do
        for SCOPE in layer global; do
            name="v6-${SCORE//+/p}-$SCOPE-t$tag"
            harness "$name" solutions/v6.py KVH_TIERS="$TIERS" KVH_SCOPE="$SCOPE" KVH_SCORE="$SCORE"
        done
    done
    # The anchor is only defined for the KVzip+ global budget (the configuration we would submit).
    harness "v6-kvzipp-global-anchor-t$tag" solutions/v6.py KVH_TIERS="$TIERS" KVH_SCOPE=global \
        KVH_SCORE=kvzip+ KVH_ANCHOR=1
done

# Keep every slot, quantise at 3/2 bits: calibrates this harness and the official judge at a known ratio.
harness v6-kvzip-layer-t1_0_3_2 solutions/v6.py KVH_TIERS=1.0:3/2 KVH_SCOPE=layer KVH_SCORE=kvzip

if [ "$DRY" = 1 ]; then
    echo "dry run: 20 harness calls, nothing executed"
    exit 0
fi

runs=()
for f in "$OUT"/*.jsonl; do
    [ "$f" = "$BASE" ] || runs+=("$f")
done
echo "== compare $((${#runs[@]} + 1)) runs"
"${KVH_PYTHON:-$ROOT/venv/bin/python}" "$ROOT/tools/compare.py" "$BASE" "${runs[@]}" | tee "$OUT/compare.txt"
echo "logs, jsonl and compare.txt in $OUT"
