# p1_pca145_c7 — C4 with the step coarsened to 2.2204 (the 123.48x point)

Byte-for-byte the C4 file except one constant: the baked step goes from `1.7764` to `2.2204`, which sets **both** the K
and the V step (with no environment set, `fk` and `fv` both fall back to it). `compress.diff` is the whole difference:
one line.

| | |
|---|---|
| compress.py sha256 | `3675c38029619d440db3ff5ff2567807659a59e7ed00b003279e467327e161fe` |
| assets.pt | **the C4 file**, sha256 `49b9dc11ae900daa891014e8891b2777f97add3e8b60c2decb466c413bc00e14`, 85,845,737 B (81.87 MiB) |
| header | `TARGET = "983"`, `RK = 1280`, `RV = 1024`, `fv = "2.2204"` |
| rank | K 1280, V 1024 per block, as C4 |

**This directory does not carry `assets.pt`** (86 MB would be a second copy of a file that is already on disk). Put this
`compress.py` next to `out/p1_pca145_c4/assets.pt`, or point `KVH_PCA_ASSETS` at it; nothing else changes.

```bash
cp out/p1_pca145_c4/assets.pt out/p1_pca145_c4/assets.pt     # the one file this directory lacks
sha256sum -c out/p1_pca145_c4/SHA256SUMS
```

## Panel result (from the controller, 129 items)

`123.48x`, `113.2%` of ref20, 16 wins / 6 losses — the same score as C4 (`108.13x`, `112.9%`) for 14% more ratio.
That is the reason this file exists: the coarse step is free quality once the V basis is wide.

## Equivalence check (CPU, synthetic KV of 500 tokens, 36 layers)

| | nbytes | tensors |
|---|---|---|
| C7 file, no environment | 834,377 | — |
| C4 file + `KVH_PCA_FK=2.2204 KVH_PCA_FV=2.2204` | 834,377 | bit-identical |

All 36 layers' decoded K and V compared with `torch.equal`: equal. So with no environment set this file behaves exactly
like C4 plus those two variables.

## Provenance

`out/p1_pca145_c4/compress.py` with the single line above rewritten; nothing else touched, so the codec, the inlined
rANS and the imports (`json/math/os/torch`) are identical to C4's.
