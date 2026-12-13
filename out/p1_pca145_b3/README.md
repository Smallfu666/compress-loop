# p1_pca145_b3 — the 16k-safe point of the same all-position PCA parent

Same `assets.pt` as `out/p1_pca145/` (sha256 `ed3f11a2…`), packed with the header at **rk 1280 / rv 768 / f 1.1369**
(about 1219 B/token). Only three constants differ from the parent file; the basis, the codec and the assets are
identical. No environment variable is needed to reproduce it.

## Why this exists

The parent (rk 1024 / rv 512 / f 1.7764, 983 B/token) scored RULER 16k **P 74.62** at 152.58x on 13 items. Three arms
on the same 13 items, same job (nano4 job 1031123, 280 s), no refit and no repack:

| arm | rk | rv | f | P | ratio | losses |
|---|---|---|---|---|---|---|
| parent | 1024 | 512 | 1.7764 | 74.62 | 152.58 | 4 |
| B1 K rank only | 1280 | 512 | 1.7764 | 82.31 | 139.18 | 3 |
| B2 precision only | 1024 | 512 | 1.1369 | 75.38 | 122.60 | 4 |
| **B3 both** | **1280** | **768** | **1.1369** | **99.23** | **97.67** | **1** |

Neither more K rank alone (+7.7) nor a finer step alone (+0.8) recovers the 16k loss; V rank 768 **and** the finer step
together give +24.6. V rank is the binding constraint at 983 B/token, which is consistent with Ivan's #169 finding that
verbatim recall needs V, not more K.

Only loss in B3: `cwe` 1.00 -> 0.90. Everything else 1.00, including `niah_multikey_2`, `niah_multikey_3` and `qa_1`,
which the parent lost.

## Numbers

- RULER 16k, 13 tasks, skip 8, 1 item each, identity 13.00/13 on the same items: **P 99.23**, ratio **97.67x**
  (per item 95.9-106.1x), bytes 19.8-30.4 MB for n = 13.5k-21.0k tokens.
- max total 7.6 s per item, max compress 1.8 s, max decompress ~1.6 s, peak 23.1 GB (H200; the official 5090 is 2-4x
  slower, so about 30 s per item, under the 60 s limit).
- Pre-registered rule (written before the job): any arm at P >= 92 on these 13 items goes to the 129-item panel; all
  three below 92 closes the line. B3 passes.

## Provenance

`compress.py` is `kvhack/solutions/p1_pca.py` packed by `kvhack/tools/p1_pack.py --target 983 --rk 1280 --rv 768
--f 1.1369`, which only rewrites the three header constants; the rANS codec is inlined and the file imports
`json/math/os/torch` only. Verified on CPU that with no environment set it reconstructs the exact byte count the
env-driven B3 arm produced (879,689 B on a synthetic 400-token cache).

## Superseded by `out/p1_pca145_c4/`

The same assets' V basis widened to rank 1024 and the step coarsened to 1.7764 keeps this exact score (12.90/13, P
99.23) at **111.17x** instead of 97.67x. Use C4 unless something in the 129-item panel says otherwise.

## Open

- Not measured: LongBench, MRCR, 4k/8k, and anything past these 13 items. That is the 129-item panel's job.
- f = 1.1369 is a grid point of the held-out sweep (1218.8 B/token), not a bisected target; the assets' step table
  still holds 983 / 819 / 700 (f 1.7764 / 2.4501 / 3.1036) for the coarser points.
