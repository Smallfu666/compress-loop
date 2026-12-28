# Shared by the submit, wait and result paths. Never fall back to a new login on nchc5.
export NANO4_HOST="${NANO4_HOST:-nano4}"
readonly NANO4_HOST
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=20)
case "$NANO4_HOST" in
  nano4) DEFAULT_PART=8gpus ;;
  nchc5) DEFAULT_PART=normal2; SSH_OPTS+=(-o ProxyCommand=false) ;;
  *) echo "gpu: unsupported NANO4_HOST" >&2; exit 2 ;;
esac
SSH_OPTS+=("$NANO4_HOST")

ssh_run() {
  if declare -F ssh > /dev/null; then ssh "${SSH_OPTS[@]}" "$@"
  else timeout -k 5 "${NANO4_SSH_TIMEOUT:-60}" ssh "${SSH_OPTS[@]}" "$@"; fi
}

load_config() {
  if [ "$NANO4_HOST" = nchc5 ]; then
    readonly NANO4_CONF NANO4_STATE
    python3 -I - "${NANO4_CONF:-}" "${NANO4_STATE:-}" "$(git rev-parse --show-toplevel)" "${1:-}" <<'PY' || exit 2
import os, pathlib, stat, sys

conf, state, repo = map(pathlib.Path, sys.argv[1:4])
if sys.argv[4]:
    dest = pathlib.Path(sys.argv[4]).resolve()
    for protected in (repo / ".runs", state):
        if dest.is_relative_to(protected.resolve()) or protected.resolve().is_relative_to(dest):
            sys.exit("gpu: --pull must be separate from receipts and accounting state")
home = pathlib.Path.home()
for path, default in [(conf, ".config/compress-loop/nano4.env"), (state, ".local/state/compress-loop")]:
    resolved = path.resolve()
    if not path.is_absolute() or resolved == (home / default).resolve() or resolved.is_relative_to(repo.resolve()):
        sys.exit("gpu: nchc5 requires separate absolute NANO4_CONF and NANO4_STATE outside the repo")
if not conf.is_file() or conf.stat().st_uid != os.getuid() or stat.S_IMODE(conf.stat().st_mode) != 0o600:
    sys.exit("gpu: nchc5 requires private NANO4_CONF (600)")
state.mkdir(mode=0o700, parents=True, exist_ok=True)
if state.stat().st_uid != os.getuid() or stat.S_IMODE(state.stat().st_mode) != 0o700:
    sys.exit("gpu: nchc5 requires private NANO4_STATE (700)")
PY
  fi
  local conf="${NANO4_CONF:-$HOME/.config/compress-loop/nano4.env}"
  [ -f "$conf" ] || { echo "gpu: $conf is missing; copy tools/nano4/nano4.env.example" >&2; exit 2; }
  source "$conf"
}

check_resources() {
  [ "$NANO4_HOST" = nchc5 ] || return 0
  if [ "$1" != normal2 ] || [ "$2" != 1 ]; then
    echo "gpu: nchc5 requires one H200 on normal2" >&2
    exit 2
  fi
  if ! [[ "$3" =~ ^[0-9]+:[0-5][0-9]:00$ && "$3" =~ [1-9] ]]; then
    echo "gpu: nchc5 requires a positive whole-minute time limit (HH:MM:00)" >&2
    exit 2
  fi
}
