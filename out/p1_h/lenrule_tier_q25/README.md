# p1_h / lenrule_tier_q25 — the 300× family's best non-collapsing point

The C7 all-position PCA codec, with each token's coefficients split into two levels and a length rule that keeps
short items at the uniform rate. Frozen: no environment variable is read.

| | |
|---|---|
| `compress.py` | sha256 `4c4df5eda244a0b8c7ae488f6b8ec222070182fc44dd5740c609d85f39a04302` |
| `assets.pt` | sha256 `f1ced1ca0886e54a909253f11d1de82d54aafe2518c5919845caa88ffa485d86`, 90,565,941 B = 86.37 MiB |
| assets kind label | `p1h` (the C4 basis, K rank 1280 / V rank 1024 fitted on public text, plus the KVzap-Linear scorer) |
| header | `TARGET="983"`, `RK=1280`, `RV=1024`, `MODE="tier"`, `Q=0.25`, `RK_LO=128`, `RV_LO=64`, `F_LO=6.0`, `UNIFORM_BELOW=6144`, top-level step 2.2204 (the C7 rate) |

## What it does

- Token 0 is stored exactly in bf16. Every other position is kept (no eviction, no mask).
- The top `q = 25%` of body positions by KVzap score (the strongest head of the strongest layer, the same aggregation
  v10 uses) are coded at the C7 rate: K rank 1280, V rank 1024, step 2.2204.
- Every other position keeps only its first 128 K / 64 V components at step 6.0; its tail coefficients are treated as
  zero. Each level has its own rANS tables.
- If the context is 6144 tokens or shorter the whole item goes to the uniform C7 rate (`q` is forced to 1.0).

## Measured (13 RULER tasks, skip 8, per-task 1, paired against identity on the same items)

| set | score | P | ratio | B/token | max total | peak |
|---|---|---|---|---|---|---|
| 16k (tier) | 10.00 / 13 | 76.92 | 382.98× | 385 | 8.5 s | 22.5 GB |
| 4k (uniform, the length rule) | 12.00 / 13 | 92.31 | 118.46× | 1245 | 5.0 s | 17.8 GB |

16k losses: `niah_multikey_2`, `niah_multikey_3`, `cwe`. 4k loss: `qa_1`.
Reference points on the same items: ref20 10.9/13, C7 (uniform, 123×) 12.90/13.

Byte-weighted total ratio with 4k and 16k items weighted 4:16 (the panel has equal item counts, so bytes go as n):
`147456 / (0.2 × 1245 + 0.8 × 385) = 147456 / 557 = 265×`. **Below the 300× target.**

## What this is not

- Not 300× overall, and 16k is 92% of ref20 rather than its equal.
- 8k is not measured yet (job 1031999 was still queued when this file was frozen).
- The tier split is what costs the three 16k needle items: the same codec at the uniform C7 rate scores 12.90/13 on
  the same 13 items, and no tail setting (rank 64/32 … 256/128, step 2.0 … 6.0) recovers them.

## Reproduce

`kvhack/solutions/p1_h.py` + `kvhack/solutions/r4s2_mask.py` (S2's guard, only used when `KVH_H_PROTECT=1`), packed by
`kvhack/tools/p1_pack.py --src kvhack/solutions/p1_h.py --target 983 --rk 1280 --rv 1024 --f 2.2204`, then
`UNIFORM_BELOW` set to 6144. Runner `kvhack/tools/p1_h.sh` (`h2`, `h2b`, `h2c`, `h2d`, `h2g`, `h2h`, `h2i` branches).
Branch `search/p1-pca145`, commit fbbb718.
