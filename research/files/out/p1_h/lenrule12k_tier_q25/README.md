# lenrule12k_tier_q25 — tier above 12k, uniform C7 below (the 8k-safe candidate)

Same codec and assets as `../lenrule_tier_q25`, with the length threshold raised from 6144 to 12000 because the tier
level **collapses at 8k**: tier q.25 lo128/64 f6 scored 5.67/13 at 8k (job 1031999) against 10.00/13 at 16k.

| | |
|---|---|
| `compress.py` | sha256 `c57bbc1b2ab950dff485ba41d9c9b58b8674bb7ec681a1b9e27f2e84563bfd4e` |
| `assets.pt` | sha256 `f1ced1ca0886e54a909253f11d1de82d54aafe2518c5919845caa88ffa485d86`, 90,565,941 B = 86.37 MiB, kind `p1h` |
| header | `MODE="tier"`, `Q=0.25`, `RK/RV=1280/1024`, `RK_LO/RV_LO=128/64`, `F_LO=6.0`, `UNIFORM_BELOW=12000`, `F_SHORT=2.2204`, top step 2.2204 |

- n <= 12000: every position at the uniform C7 rate (step 2.2204), no tier split.
- n > 12000: the top 25% of positions by KVzap score at the C7 rate, the rest at rank 128/64 with step 6.0.
- Token 0 exact in bf16 either way; no eviction, no mask; decompress runs no model.

## Expected, from the measured points

| set | measured | source |
|---|---|---|
| 4k (uniform) | 12.00/13, 118.46x | job 1031721 `d_uniform_4k` |
| 8k (uniform, this threshold) | not measured; the uniform C7 rate is what 4k uses and what 16k scores 12.90/13 at | — |
| 16k (tier) | 10.00/13, 382.98x | job 1031999 `h_tier16k` |

Byte-weighted total ratio if 8k behaves like 4k's uniform rate: about **215-240x**. The tier level is worth ~3.3x of
ratio at 16k and costs 2.9 of 13 items there; at 8k it costs 6.3 of 13, which is why the threshold is above 8k.

## Companion

`../lenrule12k_c8short_tier_q25/` is the same file with `F_SHORT=2.5362` (the C8 step) for the uniform branch: cheaper
short items, same tier above 12k. sha256 `fed4050667475908ed99d94f25fc6fb085ec23694cce3778cf05700f7eee931d`.
