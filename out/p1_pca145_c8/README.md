# p1_pca145_c8 — C4 with the step coarsened to 2.5362 (prepared, panel still running)

Byte-for-byte the C4 file except one constant: the baked step goes from `1.7764` to `2.5362`, which sets **both** the K
and the V step (with no environment set, `fk` and `fv` both fall back to it). `compress.diff` is the whole difference:
one line.

| | |
|---|---|
| compress.py sha256 | `5ca91008064d58f587a05b1f5ff108d284ab41f8b00d64d152b53090c7440dc5` |
| assets.pt | **the C4 file**, sha256 `49b9dc11ae900daa891014e8891b2777f97add3e8b60c2decb466c413bc00e14`, 85,845,737 B (81.87 MiB) |
| header | `TARGET = "983"`, `RK = 1280`, `RV = 1024`, `fv = "2.5362"` |
| rank | K 1280, V 1024 per block, as C4 |

**This directory does not carry `assets.pt`** (86 MB would be a second copy of a file that is already on disk). Put this
`compress.py` next to `out/p1_pca145_c4/assets.pt`, or point `KVH_PCA_ASSETS` at it; nothing else changes.

```bash
cp out/p1_pca145_c4/assets.pt out/p1_pca145_c4/assets.pt     # the one file this directory lacks
sha256sum -c out/p1_pca145_c4/SHA256SUMS
```

## Panel

Not measured yet: the 129-item run of this step is still in flight. It is prepared here so that a passing result needs
no repack. 2.5362 is the step the C4 assets' own table holds for 983 B/token at coded ranks 1280/768, so it is the
coarsest point that was solved on held-out public documents rather than extrapolated.

## Equivalence check (CPU, synthetic KV of 500 tokens, 36 layers)

| | nbytes | tensors |
|---|---|---|
| C8 file, no environment | 779,913 | — |
| C4 file + `KVH_PCA_FK=2.5362 KVH_PCA_FV=2.5362` | 779,913 | bit-identical |

All 36 layers' decoded K and V compared with `torch.equal`: equal. So with no environment set this file behaves exactly
like C4 plus those two variables.

## Provenance

`out/p1_pca145_c4/compress.py` with the single line above rewritten; nothing else touched, so the codec, the inlined
rANS and the imports (`json/math/os/torch`) are identical to C4's.
