#!/bin/bash
# Packs v10 arms from the store into out/pk/<name>/ (compress.py + assets.pt) so that ./x gpu pulls them back for
# upload. Arms as "name keep step_k step_v" lines on stdin. From the repo root: bash kvhack/tools/pack_out.sh < arms
STORE=${KVH_STORE:?}
test -f $STORE/klt_v1.pt -a -f $STORE/assets_kvzap.pt || { echo "bases or KVzap weights missing in the store"; exit 4; }
mkdir -p out/pk; cd kvhack
while read -r n k sk sv; do
  python tools/pack_v10.py --klt $STORE/klt_v1.pt --kvzap $STORE/assets_kvzap.pt --unit head --fit all \
    --out-dir ../out/pk/$n KVH_KEEP=$k KVH_STEP_K=$sk KVH_STEP_V=$sv > ../out/pk/$n.log 2>&1 || { tail -5 ../out/pk/$n.log; exit 5; }
  grep -h "^wrote" ../out/pk/$n.log | cut -c1-200
done
sha256sum $STORE/klt_v1.pt $STORE/assets_kvzap.pt ../out/pk/*/* | cut -c1-12
