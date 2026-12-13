# Cross-layer probe plumbing smoke (not an R² or quality experiment)

Criteria: One verified generic-text GPU diagnostic completing 6 segments, actual decoded-X statistics, valid report and no missing matrices, max 8 SU. No full-R²/quality/official submission from this smoke.

## Question

Can the corrected probe execute the real CUDA path: per-head selectors, h20c compress/decompress, packed-row indexing,
common-position coefficient alignment, ridge fitting and a held-out JSON report? Most CPU-side blockers have been
caught and repaired already; this diagnostic is the remaining go/no-go before an actual R² budget.

## Protocol

Fixed `research/kimi-r150` candidate code, public generic texts via `tools.fit_basis.plan`, h20c head basis, K1.0/V1.5.
No RULER/LongBench/MRCR/official/hidden data or per-item question/answer enters fit or scoring. Only the public fixed
KLT/KVzap assets are reused; nothing is trained on evaluation data.

Run `solutions/layerpredict_probe.py` with:
- `--segments 6 --per-segment 256 --layer-step 8 --hold-every 5 --mode both --dtype int8`;
- model/dataset revisions and fixed assets hashes recorded;
- one H200 and **8 SU hard cap**, including no retry if the script has an untriaged deterministic failure.

The `clean` arm is only arithmetic upper-bound context. Actual decision evidence must use `decoded` coefficient paths,
not clean substitutes. Each held-out pair needs its actual N/coverage shown; absent fitted matrices are rejected.

## Smoke gates

1. Script and report complete without CUDA/device/index/rANS/schema failure. There is a valid JSON report, assets hash
   and no missing matrix for each mode, and an actual nonempty prediction table is evaluated.
2. `decoded` statistics truly come from the second/decompressed reconstruction, not the clean cousin. The report has
   valid held-out coverage, no fake 0/NaN pretending to be R², and no empty ridge fit.
3. If the evaluated held-out pairs have fewer than 128 common selected positions/pair, record **insufficient**,
   not a favorable/kill R², and do not continue to the larger run.
4. Report timing and actual footprint separately from the arithmetic estimate. No archive-byte saving, quality P or
   official 150x can be claimed here. There is no retry without a locally validated diagnosis of any defect.

Only if these gates pass does it make sense to preregister a **separate measured-R² run** with enough generic
segments and held-out items. `0.6`, `0.8` or other thresholds apply only to that later measurement, not to this
plumbing validation. This diagnostic cannot by itself prove the existence of useful cross-layer redundancy.
