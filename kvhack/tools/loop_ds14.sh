#!/bin/bash
# ds r20: the tail is eating 45% of a keep-.03 budget and holds 0 of 18 retrieval answers.
# SC3 fitted nbytes on 52 (item, keep) points: a free body row costs 30.25 B, a forced tail row 76.50 B
# (2.53x, because the tail runs at half the body step). At keep .03 that is 45.1% of the bytes for 0.8%
# of the tokens, leaving the selector only 2.25% of coverage. Same bytes, tail money moved to the body:
# tailstep 1.0 gives +51% rows, TAIL 16 + tailstep 1.0 gives +74%.
set -e
export KVH_STORE=${KVH_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/kvh-lowrank}
export KVH_PYTHON=python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p out "$KVH_STORE"
[ -s "$KVH_STORE/klt_v1.pt" ] || bash kvhack/tools/probe_klt.sh
cd kvhack
pk() { local n=$1; shift
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$n" KVH_KEEP=0.03 KVH_STEP_K=1.6 KVH_STEP_V=1.5 "$@" \
    > "out/pack_$n.log" 2>&1 || { echo "pack $n failed"; tail -5 "out/pack_$n.log"; return 1; }
  echo "packed $n $*"
}
pk t128s05
pk t128s10 KVH_TAILSTEP=1.0
pk t16s10  KVH_TAIL=16 KVH_TAILSTEP=1.0
cd ..
set +e
SB_SETS="${SB_SETS:-r16}" SB_CANDS="t128s05=out/t128s05 t128s10=out/t128s10 t16s10=out/t16s10" \
  SB_GPUS="${SB_GPUS:-1}" bash kvhack/tools/sbench.sh
echo "sbench rc=$?"
