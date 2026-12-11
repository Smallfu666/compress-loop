#!/bin/bash
# Run from the repo root with the same cached model, development data and KLT as c08.
set -euo pipefail
export HF_HUB_OFFLINE=1 KVH_AGNOSTIC=1
KVH_STORE=$(cd "${KVH_STORE:?set KVH_STORE to the directory with the fitted assets}" && pwd)
if [[ -z ${KVH_DATA:-} ]]; then
  KVH_DATA=$(python -c "from huggingface_hub import snapshot_download as d; print(d('simonjegou/ruler', repo_type='dataset', revision='24adceac8a0e6532936e8d721cd9e9084d2e4686', local_files_only=True))")
fi
KVH_DATA=$(cd "$KVH_DATA" && pwd)
export KVH_STORE KVH_DATA
if [[ -n ${SB_DATA2:-} ]]; then
  SB_DATA2=$(cd "$SB_DATA2" && pwd)
  export SB_DATA2
fi
# sbench prepares both bench2 datasets, including on runs that only select LongBench.
for file in "$KVH_DATA"/{4096,8192,16384}/test-00000-of-00001.parquet \
            "${SB_DATA2:-kvhack/data}/bench2/bench2-dev.jsonl" "${SB_DATA2:-kvhack/data}/mrcr/mrcr-dev.jsonl"; do
  [[ -s "$file" ]] || { echo "Missing offline input $file" >&2; exit 3; }
done
mkdir -p out
report=$PWD/out/ctx_entropy.txt
cd kvhack
mkdir -p out
probe=$(mktemp -d out/c11_probe.XXXXXX)
cands=()
pk() {
  local name=$1
  python tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "out/$name" KVH_KEEP=0.2 "KVH_STEP_K=$2" "KVH_STEP_V=$3" \
    "KVH_TIERS=$4" > "out/pack_$name.log" 2>&1
  cands+=("$name=out/$name")
}
pk c11_k20v20 2.0 2.0 ""
KVH_ASSETS=out/c11_k20v20/assets.pt KVH_KEEP=0.2 KVH_STEP_K=2.0 KVH_STEP_V=2.0 KVH_TIERS= \
  KVH_TAILSTEP=0.5 KVH_RND=0.5 KVH_SHRINK=0 KVH_ROWNORM=0 KVH_NORM_K=0 KVH_NORM_V=0 \
  KVH_DUMP="$probe/symbols-{item}.pt" KVH_LOG="$probe/streams.jsonl" \
  python harness.py solutions/v10.py --lengths 4096,16384 --tasks niah_single_1 --per-task 1 --skip 2 \
    --revision b968826d9c46dd6066d109eabc6255188de91218 --out "$probe/items.jsonl"
python tools/ctx_entropy.py "$probe/symbols-0.pt" "$probe/symbols-1.pt" | tee "$report"
# Spend 10% fewer first-order body bits using the reference's pooled bits per body coefficient.
save_lo=$(awk -F= '$1=="body_bits_per_coefficient" && $2>0 {
  printf "%.10f", exp((0.1*$2*log(2)-0.25*log(0.7))/0.75)
}' "$report")
test -n "$save_lo"
# Bases with V 1.5 only: board 574 (V 2.0) failed although local RULER passed (#56, #57).
pk c11_h20c 1.0 1.5 ""
pk c11_h20c_save10 1.0 1.5 "0.25:0.7:$save_lo"
pk c11_k20v15 2.0 1.5 ""
pk c11_k20v15_neutral 2.0 1.5 "0.25:0.7:1.1262478804"
pk c11_k20v15_save10 2.0 1.5 "0.25:0.7:$save_lo"
cd ..
SB_SETS="r16 s16 mrcr r8 s8 mval r4 s4" SB_CANDS="${cands[*]:1}" bash kvhack/tools/sbench.sh
