#!/bin/bash
# Usage: tools/bg.sh <jobid> <name> [ENV=VAL ...] -- <harness args>   -> logs/<name>.log, results/<name>.jsonl
J=$1 N=$2; shift 2
envs=()
while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
cd /work/$USER/kvh
setsid nohup env "${envs[@]}" srun --jobid "$J" --overlap -c 8 bash tools/run.sh "$@" --out results/$N.jsonl > logs/$N.log 2>&1 < /dev/null &
echo "started $N"
