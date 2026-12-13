#!/bin/bash
# f8_finalize: everything that needs #758's assets.pt, in the order it has to happen.
#
#   bash kvhack/notes/f8_finalize.sh <assets.pt>          local (3060): verify the sha, stage the file next to the
#                                                        three candidates, write SHA256SUMS, print the job command
#   bash kvhack/notes/f8_finalize.sh --gpu [--assets P]   the job body, run through ./x gpu (needs a GPU: one model
#                                                        load per control, one for all round trips)
#   bash kvhack/notes/f8_finalize.sh --upload <assets.pt> one-time copy to /work/$USER/f8_assets/ if the file is
#                                                        only on this machine (chunked base64; ~20 min for 100 MB)
#
# The GPU half checks two things the static checks cannot: that the constant-rule build writes #758's exact bytes,
# and that each candidate's object survives compress -> torch.save -> decompress at 4k and 16k with cache length n,
# a per-head mask and finite values.
set -uo pipefail
WANT=190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8
WANT_BYTES=100763271
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
NODE_ASSETS=${NODE_ASSETS:-/work/${USER:-$(id -un)}/f8_assets/assets.pt}
# The cluster login node's ssh alias is not written here: set F8_SSH_HOST to the same alias the repo's GPU runner
# uses in your ~/.ssh/config. Only --upload needs it.
SSH_HOST=${F8_SSH_HOST:-}
CANDIDATES="f8_R0 f8_R1 f8_R2"

say() { printf '%s\n' "$*"; }
die() { say "f8_finalize: $*" >&2; exit "${2:-3}"; }
check_assets() {
    local p=$1 got n
    [ -f "$p" ] || die "no assets.pt at $p" 2
    n=$(stat -c %s "$p")
    got=$(sha256sum "$p" | cut -d' ' -f1)
    say "assets: $p"
    say "  bytes  $n (want $WANT_BYTES)"
    say "  sha256 $got"
    [ "$n" = "$WANT_BYTES" ] || die "size differs: this is not #758's file" 2
    [ "$got" = "$WANT" ] || die "sha differs: this is not #758's file, and a rebuilt one is a different codec" 2
    say "  OK: this is #758's assets.pt"
}

stage() {  # stage <assets.pt>: copy next to the candidates and write SHA256SUMS
    local p=$1 d
    for d in $CANDIDATES; do
        [ -f "$ROOT/out/$d/compress.py" ] || die "out/$d/compress.py is missing; build it first" 2
        cp -f "$p" "$ROOT/out/$d/assets.pt" || die "copy into out/$d" 2
        ( cd "$ROOT/out/$d" && sha256sum compress.py assets.pt > SHA256SUMS ) || die "SHA256SUMS in out/$d" 2
        say "staged out/$d: $(tr '\n' ' ' < "$ROOT/out/$d/SHA256SUMS")"
    done
    say ""
    say "these three assets.pt copies are 3 x 100 MB and are deliberately NOT committed (the file is not in git);"
    say "commit only compress.py + SHA256SUMS + README.md."
}

upload() {
    local p=$1 dir chunk
    [ -n "$SSH_HOST" ] || die "set F8_SSH_HOST to the login-node alias from ~/.ssh/config before --upload" 2
    check_assets "$p"
    dir=$(dirname "$NODE_ASSETS")
    ssh -o BatchMode=yes -o ConnectTimeout=20 "$SSH_HOST" "mkdir -p '$dir' && : > '$NODE_ASSETS.b64'" </dev/null \
        || die "ssh $SSH_HOST failed (one try only: log in yourself, do not loop)" 3
    local tmp; tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
    base64 -w0 "$p" > "$tmp/all.b64"
    split -b 90000 "$tmp/all.b64" "$tmp/part."
    local i=0 n; n=$(ls "$tmp"/part.* | wc -l)
    for chunk in "$tmp"/part.*; do
        i=$((i + 1))
        ssh -o BatchMode=yes "$SSH_HOST" "printf %s '$(cat "$chunk")' >> '$NODE_ASSETS.b64'" </dev/null \
            || die "upload failed at chunk $i/$n" 3
        [ $((i % 100)) = 0 ] && say "  uploaded $i/$n"
    done
    ssh -o BatchMode=yes "$SSH_HOST" "base64 -d '$NODE_ASSETS.b64' > '$NODE_ASSETS' && rm '$NODE_ASSETS.b64' && sha256sum '$NODE_ASSETS'" \
        </dev/null | tee "$tmp/got"
    grep -q "$WANT" "$tmp/got" || die "the uploaded file does not have #758's sha" 3
    say "uploaded to $NODE_ASSETS"
}

gpu() {
    local p=$1
    cd "$ROOT" || exit 3
    export KVH_STORE=${KVH_STORE:-/work/$USER/.cache/kvh-lowrank}
    export KVH_REV=b968826d9c46dd6066d109eabc6255188de91218
    export KVH_AGNOSTIC=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    local venv=${KVH_VENV:-/work/$USER/ds/r4b/venv}
    export PATH="$venv/bin:$PATH" KVH_PYTHON="$venv/bin/python"
    check_assets "$p" || exit 2
    export KVH_ASSETS=$p
    export KVH_DATA=${KVH_DATA:-$(HF_HUB_OFFLINE=1 "$KVH_PYTHON" -c "from huggingface_hub import snapshot_download as d; print(d('simonjegou/ruler', repo_type='dataset', revision='24adceac8a0e6532936e8d721cd9e9084d2e4686', allow_patterns=['4096/*','8192/*','16384/*']))" 2>/dev/null || HF_HUB_OFFLINE=0 "$KVH_PYTHON" -c "from huggingface_hub import snapshot_download as d; print(d('simonjegou/ruler', repo_type='dataset', revision='24adceac8a0e6532936e8d721cd9e9084d2e4686', allow_patterns=['4096/*','8192/*','16384/*']))")}
    test -f "$KVH_DATA/16384/test-00000-of-00001.parquet" || { echo "KVH_DATA wrong: $KVH_DATA"; exit 5; }
    mkdir -p out
    "$KVH_PYTHON" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" || exit 4
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || exit 4

    # 1. the two reference builds: #758's own source, and the constant-rule candidate (must be byte-identical to it)
    "$KVH_PYTHON" notes/f8_build.py --ref758 --out out/f8_ref758 || exit 6
    "$KVH_PYTHON" notes/f8_build.py --keep .20 --keep-rule 0.2,0.2,0.2 --out out/f8_const || exit 6
    rc=0
    for L in 4096 16384; do
        "$KVH_PYTHON" notes/f8_control.py --a out/f8_ref758/compress.py --b out/f8_const/compress.py \
            --length $L --out "out/f8_control_$L.json" || rc=$?
        say "control at $L: rc=$rc"
    done
    # 2. each candidate: compress -> torch.save -> decompress at 4k and 16k
    local sols=()
    for d in $CANDIDATES; do sols+=(--sol "out/$d/compress.py"); done
    "$KVH_PYTHON" notes/f8_roundtrip.py "${sols[@]}" --lengths 4096,16384 --out out/f8_roundtrip.json || rc=$?
    # 3. the verdict
    "$KVH_PYTHON" - <<'PY' || rc=$?
import json, os, sys
c = [json.load(open(f"out/f8_control_{L}.json")) for L in (4096, 16384) if os.path.exists(f"out/f8_control_{L}.json")]
r = json.load(open("out/f8_roundtrip.json")) if os.path.exists("out/f8_roundtrip.json") else {}
same = [x["identical"] for x in c]
print(f"control byte-identical to #758 at {[x['n'] for x in c]}: {same}")
print(f"round trips: {len(r.get('rows', []))} rows, all ok {r.get('ok')}, peak {r.get('peak_gb')} GB")
for row in r.get("rows", []):
    print(f"  {row['sol']:28s} n={row['n']:6d} ratio={row['ratio']:7.2f} kept={row['kept_frac']:.4f} "
          f"len={row['cache_len']} mask={row['mask']} finite={row['finite']} "
          f"t={row['t_compress']}s/{row['t_decompress']}s")
json.dump(dict(controls=c, roundtrip=r), open("out/f8_finalize.json", "w"), indent=1)
sys.exit(0 if all(same) and r.get("ok") else 1)
PY
    say "FINALIZE rc=$rc; out/f8_finalize.json"
    exit $rc
}

case "${1:-}" in
    --gpu)    shift; p=$NODE_ASSETS; [ "${1:-}" = --assets ] && { p=$2; shift 2; }; gpu "$p" ;;
    --upload) shift; upload "${1:?need the assets.pt path}" ;;
    -h|--help|"") sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//' ;;
    *)        p=$1; check_assets "$p" || exit 2; stage "$p"
              say ""
              say "next, when the file is already on the cluster under /work:"
              say "  ./x gpu --time 00:06:00 -- bash kvhack/notes/f8_finalize.sh --gpu --assets $NODE_ASSETS"
              say "if it is only on this machine:"
              say "  F8_SSH_HOST=<login alias> bash kvhack/notes/f8_finalize.sh --upload $p   # one time, ~20 min"
              say "  ./x gpu --time 00:06:00 -- bash kvhack/notes/f8_finalize.sh --gpu" ;;
esac
