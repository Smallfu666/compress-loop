#!/bin/bash
# Wait for nano4 jobs to end. Run it in the foreground (--max-min 9 fits the Bash timeout).
#
# Usage: wait_jobs.sh [--max-min M] [--heartbeat FILE] <jobid> [<jobid> ...]
#   --max-min M      give up after M minutes (default 600)
#   --heartbeat FILE local file; one timestamped line per poll (default ./wait_jobs_<first jobid>.heartbeat)
#
# Polls sacct over ssh every 5 min. An array job id covers all its tasks (id_N rows): active while any task is. "Ended" means sacct shows a terminal state; it says nothing about
# success. Run check_done.sh on every job afterwards.
# Exit: 0 all jobs ended, 2 max time reached, 3 ssh blocked (Permission denied at once, or 3
#       consecutive ssh failures; never retried), 4 usage.
# Env:  NANO4_HOST (default nano4), NANO4_SSH_TIMEOUT seconds (default 60).
set -uo pipefail

usage() { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 4; }

MAX_MIN=600 HB=""
INTERVAL="${WAIT_JOBS_INTERVAL_FOR_TESTS:-300}"
while [ $# -gt 0 ]; do
  case "$1" in
    --max-min) MAX_MIN="${2:?}"; shift 2 ;;
    --heartbeat) HB="${2:?}"; shift 2 ;;
    -h|--help) usage ;;
    -*) echo "unknown option $1" >&2; usage ;;
    *) break ;;
  esac
done
[ $# -ge 1 ] || usage
[[ "$MAX_MIN" =~ ^[0-9]+$ ]] || { echo "--max-min must be an integer" >&2; exit 4; }
for j in "$@"; do [[ "$j" =~ ^[0-9]+$ ]] || { echo "jobid must be numeric: $j" >&2; exit 4; }; done
JOBS=("$@")
HB="${HB:-$PWD/wait_jobs_${JOBS[0]}.heartbeat}"
IDS=$(IFS=,; echo "${JOBS[*]}")

ssh_run() {
  if declare -F ssh > /dev/null; then ssh "$@"
  else timeout -k 5 "${NANO4_SSH_TIMEOUT:-60}" ssh "$@"; fi
}
beat() { printf '%s %s\n' "$(date -Is)" "$*" >> "$HB"; }

TMP=$(mktemp) || exit 4
trap 'rm -f "$TMP"' EXIT
DEADLINE=$(( $(date +%s) + MAX_MIN * 60 ))
fails=0 poll=0 states=""
beat "start jobs=$IDS max_min=$MAX_MIN interval_s=$INTERVAL pid=$$"
while :; do
  poll=$((poll + 1))
  ssh_run -o BatchMode=yes -o ConnectTimeout=20 "${NANO4_HOST:-nano4}" \
    "sacct -j $IDS -X -n -P -o JobID,State" < /dev/null > "$TMP" 2>&1
  rc=$?
  if grep -q 'Permission denied' "$TMP"; then
    beat "poll=$poll ssh_rc=$rc BLOCKED Permission denied: socket expired, ask the human to log in"
    echo "BLOCKED: ssh Permission denied; ask the human to log in. Heartbeat: $HB"; exit 3
  fi
  if [ "$rc" -ne 0 ]; then
    fails=$((fails + 1))
    beat "poll=$poll ssh_rc=$rc fails=$fails $(head -c 200 "$TMP" | tr '\n' ' ')"
    if [ "$fails" -ge 3 ]; then
      echo "BLOCKED: 3 consecutive ssh failures (last rc=$rc). Heartbeat: $HB"; exit 3
    fi
  else
    fails=0 active=0 states=""
    for j in "${JOBS[@]}"; do
      s=$(awk -F'|' -v j="$j" '$1 == j || index($1, j "_") == 1 { split($2, a, " "); st = a[1]
          if (st ~ /^(PENDING|RUNNING|REQUEUED|RESIZING|SUSPENDED|CONFIGURING|COMPLETING|STAGE_OUT|SIGNALING)$/) act = st
          else if (fin == "") fin = st }
        END { print (act != "" ? act : fin) }' "$TMP")
      s=${s:-NOT_IN_SACCT}
      states+="$j:$s,"
      case "$s" in
        PENDING|RUNNING|REQUEUED|RESIZING|SUSPENDED|CONFIGURING|COMPLETING|STAGE_OUT|SIGNALING|NOT_IN_SACCT)
          active=$((active + 1)) ;;
      esac
    done
    beat "poll=$poll ssh_rc=0 active=$active states=${states%,}"
    if [ "$active" -eq 0 ]; then
      echo "ENDED: ${states%,}. Now run check_done.sh on each job. Heartbeat: $HB"; exit 0
    fi
  fi
  now=$(date +%s)
  if [ "$now" -ge "$DEADLINE" ]; then
    beat "poll=$poll MAX_TIME reached"
    echo "MAX_TIME: ${MAX_MIN} min passed; last states ${states%,}. Heartbeat: $HB"; exit 2
  fi
  left=$((DEADLINE - now))
  sleep $(( left < INTERVAL ? left : INTERVAL ))
done
