#!/usr/bin/env bash
# Run one command on nano4 from the committed HEAD, wait, and bring back out/.
#
# Usage: ./x gpu [--gpus N] [--time HH:MM:00] [--partition P] [--pull DIR] [--dry-run] -- <command...>
#        ./x gpu --resume <jobid> [--pull DIR]
#   The command runs in a fresh copy of HEAD and must write its results to out/. Its log is out/run.log.
#   Default: 1 GPU, 00:30:00, partition 8gpus, results in .runs/gpu-<jobid>/.
#   --resume waits for a job an earlier run left running, then checks and pulls it.
#   NANO4_WAIT_MIN minutes to wait for the job (default 600).
# On a try/ branch the committed notes/<slug>.md must fill its Criteria: line first.
# Exit: 0 job done and rc 0; 9 refused by your SU caps; 7 job still running (resume later); otherwise the
#       failing step's code.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git rev-parse --show-toplevel)"
# Job metadata lives in the clone, not in the tree that invoked it: ./x land runs this from a throwaway worktree
# and deletes it, and the job keeps running and billing after that. Results still go to the invoking tree.
COMMON="$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
STATE="$ROOT/.runs"
[ -n "$COMMON" ] && STATE="$(dirname "$COMMON")/.runs"
CONF="${NANO4_CONF:-$HOME/.config/compress-loop/nano4.env}"
CHUNK=90000
MAX_B64=20000000

GPUS=1 TIME=00:30:00 PART=8gpus PULL="" DRY=0 RESUME=""
while [ $# -gt 0 ]; do
  case $1 in
    --gpus) GPUS=$2; shift 2 ;;
    --time) TIME=$2; shift 2 ;;
    --partition) PART=$2; shift 2 ;;
    --pull) PULL=$2; shift 2 ;;
    --resume) RESUME=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --) shift; break ;;
    *) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; [ "$1" = --help ] && exit 0; exit 2 ;;
  esac
done
[ -n "$RESUME" ] || [ $# -ge 1 ] || { echo "gpu: no command after --" >&2; exit 2; }
[ -f "$CONF" ] || { echo "gpu: $CONF is missing; copy tools/nano4/nano4.env.example" >&2; exit 2; }
source "$CONF"
export NANO4_ACCOUNT

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
RUSER=""
redact() {
  local args=() user=${RUSER%%$'\n'*}
  [ -n "$user" ] && args+=(-e "s#${user}#<user>#g")
  [ -n "${NANO4_ACCOUNT:-}" ] && args+=(-e "s#${NANO4_ACCOUNT}#<account>#g")
  if [ ${#args[@]} -eq 0 ]; then cat; else sed "${args[@]}"; fi
}
say() { printf '%s\n' "$*" | redact; }
die() { say "gpu: $1" >&2; exit "${2:-3}"; }
q() { printf '%q' "$1"; }
n4() { timeout -k 5 100 ssh -o BatchMode=yes -o ConnectTimeout=20 nano4 "$1" </dev/null; }
fail_ssh() { die "$1: ssh nano4 failed. One try only: log in yourself, do not loop." 3; }

finish() {
  local job=$1 rd=$2 rc=0
  PULL="${PULL:-$ROOT/.runs/gpu-$job}"
  bash "$HERE/wait_jobs.sh" --max-min "${NANO4_WAIT_MIN:-600}" --heartbeat "$ROOT/.runs/wait-$job.log" "$job" || rc=$?
  if [ "$rc" != 0 ]; then
    say "gpu: job $job has not finished (wait_jobs rc=$rc); it is still yours and nothing was pulled."
    say "gpu: continue later with: ./x gpu --resume $job"
    exit 7
  fi
  rc=0
  bash "$HERE/check_done.sh" "$job" "$rd" > "$TMP/done.log" 2>&1 || rc=$?
  redact < "$TMP/done.log"
  mkdir -p "$PULL"
  n4 "echo N4BEGIN; tar czf - -C $(q "$rd")/out . | base64" | awk 'f; /^N4BEGIN$/{f=1}' | base64 -d | tar xzf - -C "$PULL" \
    || fail_ssh "pull of job $job"
  say "gpu: results in $PULL"
  if [ "$rc" != 0 ]; then
    tail -n 20 "$PULL/run.log" 2>/dev/null | redact || true
    say "gpu: kept the remote directory of job $job, which did not finish cleanly"
    exit "$rc"
  fi
  n4 "rm -r $(q "$rd")" || say "gpu: could not remove the remote directory of job $job"
  exit 0
}

if [ -n "$RESUME" ]; then
  [[ "$RESUME" =~ ^[0-9]+$ ]] || die "resume needs a numeric job id" 2
  INFO="$STATE/gpu-$RESUME/job"
  [ -f "$INFO" ] || die "no saved job $RESUME (looked for $INFO)" 2
  RUSER=$(sed -n 's/^user=//p' "$INFO")
  RD=$(sed -n 's/^remote=//p' "$INFO")
  [ -n "$RD" ] || die "saved job $RESUME has no remote path" 2
  finish "$RESUME" "$RD"
fi

[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] || die "commit first; the job runs HEAD" 2
BRANCH=$(git -C "$ROOT" rev-parse --abbrev-ref HEAD)
if [[ "$BRANCH" =~ ^try/[a-z0-9-]+/([a-z0-9-]+)$ ]]; then
  NOTES="notes/${BASH_REMATCH[1]}.md"
  git -C "$ROOT" show "HEAD:$NOTES" 2>/dev/null | awk '
    /^Criteria:/ { sub(/^Criteria:[ \t]*/, ""); if ($0 ~ /[^ \t]/) ok = 1; else open = 1; next }
    open && /^[ \t]*$/ { exit }
    open && /^#/ { exit }
    open { ok = 1; exit }
    END { exit !ok }' \
    || die "$NOTES has no filled Criteria: line in HEAD. Write what result counts as success, failure and void before paying for a job, commit, then run again" 2
fi
SHA=$(git -C "$ROOT" rev-parse --short=12 HEAD)
LOGIN=$(n4 'echo "N4USER:$USER"') || fail_ssh "login check"
RUSER=$(printf '%s\n' "$LOGIN" | sed -n 's/^N4USER:\([a-z_][a-z0-9_-]*\)$/\1/p')
if [ "$(printf '%s\n' "$RUSER" | grep -c .)" != 1 ]; then
  RUSER=""
  fail_ssh "login check (want exactly one N4USER line)"
fi
RD="/work/$RUSER/compress-loop/$SHA-$(date +%m%d%H%M%S)-$$"

git -C "$ROOT" archive HEAD -o "$TMP/src.tar"
{
  printf '#!/bin/bash\nset -uo pipefail\nRD=%q\nGPUS=%q\nCMD=%q\n' "$RD" "$GPUS" "$(printf '%q ' "$@")"
  printf 'NANO4_RUN=%q\n' "${NANO4_RUN:-}"
  cat <<'JOB'
cd "$RD"
mkdir -p out
T0=$(date +%s)
trap 'rc=$?; printf "{\"job_id\":\"%s\",\"exit_status\":%d,\"elapsed_s\":%d}\n" "$SLURM_JOB_ID" "$rc" "$(( $(date +%s) - T0 ))" > marker.json' EXIT
export HF_HOME=/work/$USER/.cache/huggingface XDG_CACHE_HOME=/work/$USER/.cache PIP_CACHE_DIR=/work/$USER/.cache/pip
export TMPDIR=/work/$USER/tmp/$SLURM_JOB_ID PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONNOUSERSITE=1
mkdir -p "$TMPDIR"
seen=$(nvidia-smi -L | grep -c '^GPU ')
[ "$seen" = "$GPUS" ] || { echo "GATE gpu_count seen=$seen want=$GPUS" | tee out/run.log; echo 13 > rc_main.txt; exit 13; }
JOB
  printf '%s\n' "${NANO4_SETUP:-:}"
  cat <<'JOB'
eval "$NANO4_RUN bash -c $(printf %q "$CMD")" > out/run.log 2>&1
rc=$?
echo "$rc" > rc_main.txt
exit "$rc"
JOB
} > "$TMP/job.sh"
tar -C "$TMP" -rf "$TMP/src.tar" --transform='s#^job.sh$#.job.sh#' job.sh
gzip -n "$TMP/src.tar"
SUM=$(sha256sum "$TMP/src.tar.gz" | cut -d' ' -f1)
base64 -w0 "$TMP/src.tar.gz" > "$TMP/b64"
[ "$(wc -c < "$TMP/b64")" -le "$MAX_B64" ] || die "HEAD is too large to ship; keep data on /work" 2

n4 "mkdir -p $(q "$RD") && : > $(q "$RD")/.b64" || fail_ssh "mkdir"
split -b "$CHUNK" "$TMP/b64" "$TMP/part."
for f in "$TMP"/part.*; do n4 "printf %s '$(cat "$f")' >> $(q "$RD")/.b64" || fail_ssh "upload"; done
n4 "cd $(q "$RD") && base64 -d .b64 > .src.tgz && echo '$SUM  .src.tgz' | sha256sum -c --quiet && tar xzf .src.tgz && rm .b64 .src.tgz" \
  || fail_ssh "unpack"

rc=0
OPTS=(--job-name="${NAME_PREFIX}$SHA" --time="$TIME" --gres="gpu:$GPUS" --partition="$PART" --nodes=1
      --cpus-per-task=$((GPUS * 12)) --mem=$((GPUS * 180))G --output="$RD/slurm.out")
[ -z "${NANO4_EXCLUDE:-}" ] || OPTS+=(--exclude="$NANO4_EXCLUDE")
DRY_RUN=$DRY bash "$HERE/submit.sh" "$RD" .job.sh "${OPTS[@]}" > "$TMP/submit.log" 2>&1 || rc=$?
redact < "$TMP/submit.log"
[ "$rc" = 0 ] || exit "$rc"
[ "$DRY" = 0 ] || { n4 "rm -r $(q "$RD")" || true; exit 0; }
JOB=$(tail -n 1 "$TMP/submit.log")
[[ "$JOB" =~ ^[0-9]+$ ]] || die "unexpected sbatch output: $JOB" 5

mkdir -p "$STATE/gpu-$JOB"
printf 'jobid=%s\nremote=%s\nuser=%s\nsha=%s\n' "$JOB" "$RD" "$RUSER" "$SHA" > "$STATE/gpu-$JOB/job"
finish "$JOB" "$RD"
