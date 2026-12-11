#!/bin/bash
# Usage: tools/bg.sh <existing-jobid> <name> [ENV=VAL ...] -- <harness args>
set -euo pipefail
J=$1 N=$2; shift 2
[[ "$J" =~ ^[0-9]+$ && "$N" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo "invalid job id or run name" >&2; exit 2; }
envs=()
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
[ "$#" -gt 1 ] || { echo "missing -- and harness arguments" >&2; exit 2; }
shift
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${KVH_ROOT:-$HERE}"
mkdir -p logs results
[ ! -e "logs/$N.log" ] && [ ! -e "results/$N.jsonl" ] || { echo "run name already exists" >&2; exit 2; }
setsid nohup env "${envs[@]}" srun --jobid "$J" --overlap -c 8 bash tools/run.sh "$@" --out "results/$N.jsonl" > "logs/$N.log" 2>&1 < /dev/null &
echo "started $N"
