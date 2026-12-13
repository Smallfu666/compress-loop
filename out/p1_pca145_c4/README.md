# p1_pca145_c4 — rk 1280 / rv 1024, f 1.7764: the same quality as B3 at 111.17x instead of 97.67x

Same codec, same public-text fit, same 13 RULER 16k self-test items. What changed against `out/p1_pca145_b3/` is the
stored V basis (rank 768 -> 1024) and the step that goes with it. **It matches B3's score exactly and is 13.8% cheaper.**

| | B3 (`out/p1_pca145_b3/`) | **C4 (this dir)** |
|---|---|---|
| rk / rv / f | 1280 / 768 / 1.1369 | **1280 / 1024 / 1.7764** |
| assets | `ed3f11a2…`, 76,405,069 B (72.87 MiB) | **`49b9dc11…`, 85,845,737 B (81.87 MiB)** |
| 13-item score | 12.90 / 13 | **12.90 / 13** |
| P | 99.23 | **99.23** |
| ratio at 16k | 97.67x | **111.17x** |
| losses | `cwe` 0.90 | `cwe` 0.90 |

## The six arms (one job, the GPU job 1031332, 537 s, same 13 items, identity 13.00/13)

| arm | rk / rv / f | assets | score | P | ratio | losses |
|---|---|---|---|---|---|---|
| C1 | 1280 / 768 / 1.4211 | old | 11.80 | 90.77 | 109.05 | cwe 0.80, qa_1 0 |
| C2 | 1280 / 768 / 1.7764 | old | 11.90 | 91.54 | 123.00 | niah_multikey_2 0, cwe 0.90 |
| C3 | 1280 / 1024 / 1.4211 | new | 12.00 | 92.31 | 98.40 | qa_1 0 |
| **C4** | **1280 / 1024 / 1.7764** | **new** | **12.90** | **99.23** | **111.17** | cwe 0.90 |
| C5 | 1024 / 1024 / 1.4211 | new | 12.00 | 92.31 | 106.31 | qa_1 0 |
| C6 | 1024 / 768 / 1.1369 | old | 10.80 | 83.08 | 106.71 | niah_multikey_3 0, cwe 0.80, qa_1 0 |

What the table says:

- **V rank buys the right to coarsen the step.** At V 768 (old assets) going from f 1.1369 to 1.7764 costs 8 points
  (B3 99.23 -> C2 91.54) for 26% ratio. At V 1024 it costs nothing (C3 92.31 -> C4 99.23 for +13% ratio).
- **K 1280 is necessary.** C6 vs B3 (same rv 768, same f 1.1369, only K 1024 instead of 1280): 83.08 vs 99.23.
- **K 1280 is not sufficient without V.** C5 (K 1024, V 1024, f 1.4211) ties C3 at 12.00; the top row needs both wide.
- The winner by the pre-registered rule (score >= 12, highest ratio) is C4.

## Config and files

- `compress.py` sha256 `2e5d4e1cfb278871adb720462881ca76a336edfb15ae1f40d4443be4b98a0515`: header
  `TARGET="983"`, `RK = 1280`, `RV = 1024`, and `fv = "1.7764"` baked, so no environment is needed. rANS inlined,
  imports `json/math/os/torch` only, `decompress()` runs no model.
- `assets.pt` sha256 `49b9dc11ae900daa891014e8891b2777f97add3e8b60c2decb466c413bc00e14`, 85,845,737 B = 81.87 MiB
  (< 104,857,600 B). Basis values: 2x18432x(1280+1024) = 84,934,656 int8, plus per-column scales, off/scale and the
  eigenvalues. Same 409,400 public-text tokens as the other two assets files, same 50 documents; no RULER, LongBench or
  MRCR text.
- Its step table (solved at the coded ranks 1280/768 on the 6 held-out public documents) is
  `{"983": 2.5362, "819": 3.2386, "700": 3.8703}`; the file does not use it, but `KVH_PCA_F=""` plus
  `KVH_PCA_TARGET=819` on a repacked header would.
- Verified on CPU: with no environment set the frozen file reproduces the env-driven C4 byte count exactly
  (810,697 B on a synthetic 400-token cache).

## Timing

max total 7.3 s per item at 16k, max compress 1.7 s, peak 23.3 GB on an H200. The official 5090 is 2-4x slower, so
about 30 s per item, inside the 60 s limit.

## Open

Only these 13 items at 16k. Nothing on LongBench, MRCR, 4k or 8k, and nothing past these 13 — the 129-item panel
decides. `cwe` at 0.90 is the one loss in both B3 and C4.
