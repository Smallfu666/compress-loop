#!/bin/bash
# Run from the repo root inside the allocation. Stage the WikiText shard in HF_HOME first.
set -euo pipefail
: "${KVH_STORE:?set KVH_STORE to the directory with the KLT and KVzap weights}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

# sbench has online fallbacks for missing dev data. Resolve its inputs from the cache first.
if [[ -z ${KVH_DATA:-} ]]; then
  KVH_DATA=$(python -c "from huggingface_hub import snapshot_download as d; print(d('simonjegou/ruler', repo_type='dataset', revision='24adceac8a0e6532936e8d721cd9e9084d2e4686', local_files_only=True))")
fi
KVH_DATA=$(cd "$KVH_DATA" && pwd)
export KVH_DATA
if [[ -n ${SB_DATA2:-} ]]; then
  SB_DATA2=$(cd "$SB_DATA2" && pwd)
  export SB_DATA2
fi
for file in "$KVH_DATA"/{4096,8192,16384}/test-00000-of-00001.parquet \
            "${SB_DATA2:-kvhack/data}/bench2/bench2-dev.jsonl" "${SB_DATA2:-kvhack/data}/mrcr/mrcr-dev.jsonl"; do
  [[ -s "$file" ]] || { echo "Missing offline bench input $file" >&2; exit 3; }
done

out=kvhack/out
mkdir -p "$out"
python kvhack/tools/sens.py --corpus wikitext --segments 3 --max-len 2048 --cont 64 --eps 0.02,0.08 \
  --out "$out/c05_sens.pt" --dump "$out/c05_sens.json" | tee "$out/c05_sens.log"

pack() {
  local name=$1 k=$2 v=$3
  shift 3
  python kvhack/tools/pack_v10.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "$out/$name" "$@" KVH_KEEP=0.20 KVH_STEP_K="$k" KVH_STEP_V="$v" \
    | tee "$out/pack_$name.log"
}
pack c05_h20c_sens 1.0 1.5 --sens "$out/c05_sens.pt"
pack c05_h20d_sens 1.3 2.0 --sens "$out/c05_sens.pt"
pack c05_h20c 1.0 1.5
SB_CANDS="c05_h20c_sens=out/c05_h20c_sens c05_h20d_sens=out/c05_h20d_sens c05_h20c=out/c05_h20c" \
  bash kvhack/tools/sbench.sh
