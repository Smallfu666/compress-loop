#!/bin/bash
# Decide whether a nano4 job finished, from the job's own files only (never sacct State).
#
# Usage: check_done.sh [options] <jobid> <outdir-on-nano4>
#   --marker PATH   marker JSON written by the job's EXIT trap. Default: <outdir>/marker.json,
#                   else <outdir>/job_<jobid>.json. The kv-pos runner writes it outside OUT
#                   (<repo>/handoff/job_done/job_<jobid>.json): pass that path.
#   --expect N      number of finished cells the job must have written
#   --cells GLOB    files that count as finished cells, relative to outdir (default: jobs/*.json)
#   --rc GLOB       rc files, relative to outdir (default: **/rc*.txt and **/arm_rc.txt)
#   --status GLOB   status files (default: **/status*.json)
#   --no-rc         do not require any rc file
#
# Convention the defaults follow (sbatch_template.sh, lowprec kv-pos run_nano4_kp.sh / kp_live.py):
#   marker JSON  {"job_id": "...", "exit_status": N, ...}, written last by an EXIT trap
#   rc files     one integer: the exit code of the payload (rc_<mode>.txt, arms/<arm>/arm_rc.txt)
#   arm_status.txt  "<name> rc=N elapsed_s=..."
#   status JSON  {"code": N, "cut": K, ...}; cut = cells skipped because the wall-time deadline came
#   cells        one file per finished cell (kp_live: <out>/jobs/*.json)
#
# Exit: 0 DONE, 1 FAILED, 2 TRUNCATED (wall-time cut or fewer cells than expected),
#       3 NO_MARKER (still running, or killed before the EXIT trap ran), 4 usage, 5 ssh failure.
# Env:  NANO4_HOST (default nano4), NANO4_SSH_TIMEOUT seconds (default 60).
set -uo pipefail

usage() { sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 4; }

MARKER="" EXPECT="" CELLS="jobs/*.json" RCG="**/rc*.txt **/arm_rc.txt" STG="**/status*.json" NEED_RC=1
while [ $# -gt 0 ]; do
  case "$1" in
    --marker) MARKER="${2:?}"; shift 2 ;;
    --expect) EXPECT="${2:?}"; shift 2 ;;
    --cells) CELLS="${2:?}"; shift 2 ;;
    --rc) RCG="${2:?}"; shift 2 ;;
    --status) STG="${2:?}"; shift 2 ;;
    --no-rc) NEED_RC=0; shift ;;
    -h|--help) usage ;;
    --) shift; break ;;
    -*) echo "unknown option $1" >&2; usage ;;
    *) break ;;
  esac
done
[ $# -eq 2 ] || usage
JOB="$1" OUT="$2"
[[ "$JOB" =~ ^[0-9]+$ ]] || { echo "jobid must be numeric: $JOB" >&2; exit 4; }
[ -z "$EXPECT" ] || [[ "$EXPECT" =~ ^[0-9]+$ ]] || { echo "--expect must be an integer" >&2; exit 4; }

read -r -d '' REMOTE <<'EOS'
set -u
job=$1 out=$2 marker=$3 expect=$4 cells=$5 rcg=$6 stg=$7 need_rc=$8
fail=() trunc=()
cd "$out" 2>/dev/null || { echo "VERDICT NO_MARKER outdir $out does not exist"; exit 3; }
shopt -s nullglob globstar
if [ -z "$marker" ]; then
  for m in marker.json "job_$job.json"; do [ -f "$m" ] && { marker=$m; break; }; done
fi
info=$(sacct -j "$job" -X -n -P -o State,ElapsedRaw,TimelimitRaw 2>/dev/null | head -n 1)
echo "info sacct State|ElapsedRaw|TimelimitRaw (not used for the verdict): ${info:-unavailable}"
if [ -z "$marker" ] || [ ! -f "$marker" ]; then
  echo "VERDICT NO_MARKER no marker (${marker:-marker.json, job_$job.json}): still running, or killed by the wall-time limit / node fault before the EXIT trap"
  exit 3
fi
mj=$(tr -d '\n' < "$marker")
echo "marker $marker: $mj"
mid=$(printf '%s' "$mj" | grep -o '"job_id": *"\{0,1\}[0-9a-z_]*' | grep -o '[0-9a-z_]*$')
mrc=$(printf '%s' "$mj" | grep -o '"exit_status": *-\{0,1\}[0-9]*' | grep -o -- '-\{0,1\}[0-9]*$')
[ -n "$mid" ] && [ "$mid" != "$job" ] && fail+=("marker belongs to job $mid (stale)")
[ -z "$mrc" ] && fail+=("marker has no exit_status")
[ -n "$mrc" ] && [ "$mrc" != 0 ] && fail+=("marker exit_status=$mrc")
nrc=0
for f in $rcg; do
  nrc=$((nrc + 1)); v=$(tr -d ' \n\r' < "$f")
  echo "rc $f=$v"
  [ "$v" = 0 ] || fail+=("$f=$v")
done
[ "$need_rc" = 1 ] && [ "$nrc" = 0 ] && fail+=("no rc file matched: $rcg")
for f in **/arm_status.txt; do
  l=$(head -n 1 "$f"); echo "arm_status $f: $l"
  r=$(printf '%s' "$l" | grep -o 'rc=-\{0,1\}[0-9]*' | head -n 1)
  [ "$r" = rc=0 ] || fail+=("$f: ${r:-no rc}")
done
for f in $stg; do
  c=$(grep -o '"code": *-\{0,1\}[0-9]*' "$f" | head -n 1 | grep -o -- '-\{0,1\}[0-9]*$')
  k=$(grep -o '"cut": *[0-9]*' "$f" | grep -o '[0-9]*$' | sort -n | tail -n 1)
  echo "status $f: code=${c:-?} cut=${k:-?}"
  [ -n "$c" ] && [ "$c" != 0 ] && fail+=("$f code=$c")
  [ -n "$k" ] && [ "$k" -gt 0 ] && trunc+=("$f cut=$k (wall-time deadline)")
done
if [ -n "$expect" ]; then
  n=0; for f in $cells; do n=$((n + 1)); done
  echo "cells $cells: $n of $expect"
  [ "$n" -lt "$expect" ] && trunc+=("cells $n < expected $expect")
  [ "$n" -gt "$expect" ] && fail+=("cells $n > expected $expect")
fi
if [ ${#fail[@]} -gt 0 ]; then
  echo "VERDICT FAILED $(IFS=';'; echo "${fail[*]}")${trunc:+; also ${trunc[*]}}"; exit 1
fi
if [ ${#trunc[@]} -gt 0 ]; then
  echo "VERDICT TRUNCATED $(IFS=';'; echo "${trunc[*]}")"; exit 2
fi
echo "VERDICT DONE job $job"
exit 0
EOS

q() { printf '%q' "$1"; }
B64=$(printf '%s\n' "$REMOTE" | base64 -w0)
CMD="printf %s $B64 | base64 -d | bash -s -- $(q "$JOB") $(q "$OUT") $(q "$MARKER") $(q "$EXPECT") $(q "$CELLS") $(q "$RCG") $(q "$STG") $NEED_RC"

ssh_run() {
  if declare -F ssh > /dev/null; then ssh "$@"
  else timeout -k 5 "${NANO4_SSH_TIMEOUT:-60}" ssh "$@"; fi
}
TMP=$(mktemp) || exit 5
trap 'rm -f "$TMP"' EXIT
ssh_run -o BatchMode=yes -o ConnectTimeout=20 "${NANO4_HOST:-nano4}" "$CMD" < /dev/null > "$TMP" 2>&1
rc=$?
cat "$TMP"
if grep -q 'Permission denied' "$TMP"; then
  echo "ssh: socket expired, MFA needed. Ask the human to log in; do not retry." >&2; exit 5
fi
grep -q '^VERDICT ' "$TMP" || { echo "ssh failed (rc=$rc), no verdict" >&2; exit 5; }
exit "$rc"
