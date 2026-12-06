#!/usr/bin/env bash
# Run one command on nano4 from the committed HEAD, wait, and bring back out/.
#
# Usage: ./x gpu [--gpus N] [--time HH:MM:00] [--partition P] [--pull DIR] [--dry-run] -- <command...>
#   The command runs in a fresh copy of HEAD and must write its results to out/. Its log is out/run.log.
#   Default: 1 GPU, 00:30:00, partition 8gpus, results in .runs/gpu-<jobid>/.
# Exit: 0 job done and rc 0; 9 refused by your SU caps; otherwise the failing step's code.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git rev-parse --show-toplevel)"
CONF="${NANO4_CONF:-$HOME/.config/compress-loop/nano4.env}"
CHUNK=90000
MAX_B64=20000000

GPUS=1 TIME=00:30:00 PART=8gpus PULL="" DRY=0
while [ $# -gt 0 ]; do
  case $1 in
    --gpus) GPUS=$2; shift 2 ;;
    --time) TIME=$2; shift 2 ;;
    --partition) PART=$2; shift 2 ;;
    --pull) PULL=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --) shift; break ;;
    *) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; [ "$1" = --help ] && exit 0; exit 2 ;;
  esac
done
[ $# -ge 1 ] || { echo "gpu: no command after --" >&2; exit 2; }
[ -f "$CONF" ] || { echo "gpu: $CONF is missing; copy tools/nano4/nano4.env.example" >&2; exit 2; }
source "$CONF"
export NANO4_ACCOUNT
[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] || { echo "gpu: commit first; the job runs HEAD" >&2; exit 2; }

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
n4() { timeout -k 5 100 ssh -o BatchMode=yes -o ConnectTimeout=20 nano4 "$1" </dev/null; }
fail_ssh() { echo "gpu: ssh nano4 failed at: $1. One try only: log in yourself, do not loop." >&2; exit 3; }

SHA=$(git -C "$ROOT" rev-parse --short=12 HEAD)
RUSER=$(n4 'echo "N4USER:$USER"' | sed -n 's/^.*N4USER://p') || fail_ssh "login check"
[ -n "$RUSER" ] || fail_ssh "login check"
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
[ "$(wc -c < "$TMP/b64")" -le "$MAX_B64" ] || { echo "gpu: HEAD is too large to ship; keep data on /work" >&2; exit 2; }

n4 "mkdir -p $RD && : > $RD/.b64" || fail_ssh "mkdir"
split -b "$CHUNK" "$TMP/b64" "$TMP/part."
for f in "$TMP"/part.*; do n4 "printf %s '$(cat "$f")' >> $RD/.b64" || fail_ssh "upload"; done
n4 "cd $RD && base64 -d .b64 > .src.tgz && echo '$SUM  .src.tgz' | sha256sum -c --quiet && tar xzf .src.tgz && rm .b64 .src.tgz" || fail_ssh "unpack"

rc=0
OPTS=(--job-name="${NAME_PREFIX}$SHA" --time="$TIME" --gres="gpu:$GPUS" --partition="$PART" --nodes=1
      --cpus-per-task=$((GPUS * 12)) --mem=$((GPUS * 180))G --output="$RD/slurm.out")
[ -z "${NANO4_EXCLUDE:-}" ] || OPTS+=(--exclude="$NANO4_EXCLUDE")
DRY_RUN=$DRY bash "$HERE/submit.sh" "$RD" .job.sh "${OPTS[@]}" > "$TMP/submit.log" || rc=$?
sed "s#$RUSER#<user>#g" "$TMP/submit.log"
[ "$rc" = 0 ] || exit "$rc"
[ "$DRY" = 0 ] || { n4 "rm -r $RD" || true; exit 0; }
JOB=$(tail -n 1 "$TMP/submit.log")

mkdir -p "$ROOT/.runs"
bash "$HERE/wait_jobs.sh" --heartbeat "$ROOT/.runs/wait-$JOB.log" "$JOB"
rc=0
bash "$HERE/check_done.sh" "$JOB" "$RD" > "$TMP/done.log" 2>&1 || rc=$?
sed "s#$RUSER#<user>#g" "$TMP/done.log"
PULL="${PULL:-$ROOT/.runs/gpu-$JOB}"
mkdir -p "$PULL"
n4 "echo N4BEGIN; tar czf - -C $RD/out . | base64" | sed '1,/^N4BEGIN$/d' | base64 -d | tar xzf - -C "$PULL" || fail_ssh "pull of $RD/out (job $JOB)"
echo "gpu: results in $PULL"
if [ "$rc" != 0 ]; then tail -n 20 "$PULL/run.log" 2>/dev/null || true; fi
exit "$rc"
