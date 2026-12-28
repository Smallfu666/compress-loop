#!/usr/bin/env bash
# Submit one nano4 job under your own account and your own SU caps. Called by gpu.sh.
# Usage: [DRY_RUN=1] nano4_submit.sh REMOTE_DIR SCRIPT --job-name=<prefix>X --time=T --gres=gpu:N [--array=SPEC] [--partition=P] [other sbatch opts]
# Refuses (exit 9) when the worst case (GPUs x time limit x tasks x rate) would break a cap in your nano4.env.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/cluster.sh"
load_config
STATE_DIR="${NANO4_STATE:-$HOME/.local/state/compress-loop}"
mkdir -p "$STATE_DIR"
SSH=(timeout -k 5 90 ssh "${SSH_OPTS[@]}")
die() { echo "nano4_submit: $1" >&2; exit "${2:-9}"; }

[ $# -ge 2 ] || die "usage: submit.sh REMOTE_DIR SCRIPT [sbatch options]" 2
REMOTE_DIR=$1 SCRIPT=$2; shift 2
[ -n "${NANO4_ACCOUNT:-}" ] || die "NANO4_ACCOUNT is not set (see nano4.env.example)" 2

name= tlim= gpus= array= part=8gpus
for o in "$@"; do
  if [ "$NANO4_HOST" = nchc5 ]; then
    case $o in
      --job-name=*|--time=*|--partition=normal2|--gres=gpu:1|--gpus=1|--gpus-per-node=1|--nodes=1) ;;
      --cpus-per-task=*|--mem=*|--output=*|--exclude=*) ;;
      *) die "unsupported nchc5 option; use one H200 on one node without arrays" 2 ;;
    esac
  fi
  case $o in
    --job-name=*) name=${o#*=} ;;
    --time=*) tlim=${o#*=} ;;
    --gres=gpu:*) gpus=${o##*:} ;;
    --gpus=*|--gpus-per-node=*) gpus=${o#*=} ;;
    --array=*) array=${o#*=} ;;
    --partition=*) part=${o#*=} ;;
    --account=*|-A*) die "do not pass --account; the wrapper adds it" 2 ;;
    -J*|-t*|-a*|-p*|-G*) die "use the long --opt=value form for $o" 2 ;;
  esac
done
check_resources "$part" "$gpus" "$tlim"
[[ $name == "$NAME_PREFIX"* ]] || die "--job-name must start with $NAME_PREFIX (got '${name}')" 2
[ -n "$tlim" ] || die "--time=... is required on the command line" 2
[[ $gpus =~ ^[0-9]+$ ]] && [ "$gpus" -ge 1 ] || die "--gres=gpu:N or --gpus=N is required" 2

exec 9>"$STATE_DIR/submit.lock"
flock -w 120 9 || die "another submit holds the lock" 3
[ ! -e "$STATE_DIR/LOCKED" ] || die "budget LOCKED: $(head -c 300 "$STATE_DIR/LOCKED")"
same=$(grep -c "\"ts\":\"$(date +%F).*\"name\":\"$name\"" "$STATE_DIR/submits.jsonl" 2>/dev/null || true)
allow=$(cat "$STATE_DIR/allow_resubmit_$name" 2>/dev/null || echo 0)
[ "${same:-0}" -lt $((3 + allow)) ] || die "'$name' already submitted ${same}x today: find out why it fails; a person may write N to $STATE_DIR/allow_resubmit_$name"

req=$(python3 -I "$HERE/su_ledger.py" request --gpus "$gpus" --time "$tlim" --array "$array" --partition "$part")
req_su=$(python3 -I -c 'import json,sys;print(json.load(sys.stdin)["request_su"])' <<<"$req")

acct=$("${SSH[@]}" "echo N4BEGIN; sacct -X -n -P -S $PERIOD_START -o JobID,JobName%60,State,Partition,ElapsedRaw,TimelimitRaw,ReqTRES%120,AllocTRES%120,Submit" </dev/null) \
  || die "sacct over ssh failed (no retry; see the nano4 skill, Access)" 4
acct=$(printf '%s\n' "$acct" | awk 'f; /^N4BEGIN$/{f=1}')
led=$(python3 -I "$HERE/su_ledger.py" ledger --prefix "$NAME_PREFIX" --today "$(date +%F)" \
        --submits "$STATE_DIR/submits.jsonl" --period "$PERIOD_START" <<<"$acct")
read -r committed today bad <<<"$(python3 -I -c 'import json,sys;d=json.load(sys.stdin);print(d["committed_su"],d["today_committed_su"],len(d["bad"]))' <<<"$led")"
[ "$bad" = 0 ] || die "sacct printed $bad line(s) this wrapper cannot read; refusing (check PERIOD_START and the sacct format)" 4

verdict=$(python3 -I - "$req_su" "$committed" "$today" "$CAP_SU" "$PER_JOB_SU" "$PER_DAY_SU" <<'EOF'
import sys
r, c, t, cap, job, day = map(float, sys.argv[1:])
bad = []
if r > job: bad.append(f"request {r:.1f} SU > per-job cap {job:.0f}")
if c + r > cap: bad.append(f"committed {c:.1f} + request {r:.1f} > total cap {cap:.0f}")
if t + r > day: bad.append(f"today {t:.1f} + request {r:.1f} > per-day cap {day:.0f}")
print("; ".join(bad) if bad else "OK")
EOF
)
echo "nano4_submit: request=${req_su} SU worst case; committed=${committed}; today=${today}; cap=${CAP_SU}"
[ "$verdict" = OK ] || die "REFUSED: $verdict"

# The Slurm per-user job limit counts every job of the login, including work outside this repo.
if [ -n "${MAX_JOBS:-}" ]; then
  [[ $MAX_JOBS =~ ^[0-9]+$ ]] || die "MAX_JOBS must be a whole number (got '$MAX_JOBS')" 2
  tasks=$(python3 -I -c 'import json,sys;print(json.load(sys.stdin)["tasks"])' <<<"$req")
  jobs=$("${SSH[@]}" 'echo N4BEGIN; squeue -h -r -u "$USER" -o %i' </dev/null) \
    || die "squeue over ssh failed (no retry; see the nano4 skill, Access)" 4
  jobs=$(printf '%s\n' "$jobs" | awk 'f && NF {n++} /^N4BEGIN$/ {f=1} END {print n+0}')
  echo "nano4_submit: jobs of this login queued or running=$jobs; this request=$tasks; MAX_JOBS=$MAX_JOBS"
  [ $((jobs + tasks)) -le "$MAX_JOBS" ] || die "REFUSED: $jobs job(s) already queued or running + $tasks > MAX_JOBS $MAX_JOBS"
fi

q=$(printf ' %q' "$@")
"${SSH[@]}" "test -f $(printf %q "$REMOTE_DIR")/$(printf %q "$SCRIPT")" </dev/null \
  || die "remote script not found: $REMOTE_DIR/$SCRIPT (SCRIPT is relative to REMOTE_DIR)" 6
if [ "${DRY_RUN:-0}" = 1 ]; then
  shown=$(sed -E 's/--exclude=[^ ]+/--exclude=<your list>/' <<<"$q")
  echo "nano4_submit: DRY RUN OK, would run in $REMOTE_DIR: sbatch --parsable --account=<from stdin>$shown $SCRIPT"
  exit 0
fi
remote="read -r A; cd $(printf %q "$REMOTE_DIR") && sbatch --parsable --account=\"\$A\"$q $(printf %q "$SCRIPT")"
errf=$(mktemp); trap 'rm -f "$errf"' EXIT
out=""
if ! out=$("${SSH[@]}" "$remote" 2>"$errf" <<<"$NANO4_ACCOUNT"); then
  die "sbatch failed: $(tail -n 3 "$errf" | tr '\n' ' ' | sed 's/  */ /g')" 5
fi
jobid=$(tail -n 1 <<<"$out"); jobid=${jobid%%;*}
[[ $jobid =~ ^[0-9]+$ ]] || die "unexpected sbatch output: $jobid" 5
printf '{"ts":"%s","jobid":%s,"name":"%s","gpus":%s,"time":"%s","array":"%s","partition":"%s","request_su":%s}\n' \
  "$(date -Is)" "$jobid" "$name" "$gpus" "$tlim" "$array" "$part" "$req_su" >>"$STATE_DIR/submits.jsonl"
echo "$jobid"
