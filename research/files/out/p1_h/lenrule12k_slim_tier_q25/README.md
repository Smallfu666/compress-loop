# lenrule12k_slim_tier_q25 — the 12k length rule with S3's slim container

Identical coding to `../lenrule12k_tier_q25/` (same tier split, same ranks, same steps, same length threshold) with
S3's container: the rANS header (alphabet, used map, per-group frequency tables, states, escapes, modes) and the
token-0 sink are zlib'd and shipped as uint8 tensors instead of raw int16/bytes; the renormalisation words stay raw.

| | |
|---|---|
| `compress.py` | sha256 `a70b882fa58387c5a61a1a862f1cb8203be3e98d42c2bd335eee72b3b7493686` |
| `assets.pt` | sha256 `f1ced1ca0886e54a909253f11d1de82d54aafe2518c5919845caa88ffa485d86`, 90,565,941 B = 86.37 MiB, kind `p1h` |
| header | `MODE="tier"`, `Q=0.25`, `RK/RV=1280/1024`, `RK_LO/RV_LO=128/64`, `F_LO=6.0`, `UNIFORM_BELOW=12000`, `F_SHORT=2.2204`, top step 2.2204, `slim = True` |

## Verified

Decoded K and V are **bit-identical** to the non-slim file on the same input (36 layers, `torch.equal`), at
n = 400 / 3000 / 16000 and in both `tier` and `drop` modes; the sink token stays exact. Byte savings on synthetic
input: -38.5% at n=400, -13.8% at n=3000, -10.2% in drop mode. S3 measured the real-data effect on 13 items:
4k uniform 118.46 -> 121.78x (+2.8%), 16k tier 383 -> 391.10x (+2.1%) with the same 10.00/13 and the same three losses.

## Expected

| set | expected |
|---|---|
| 4k (uniform) | 12.00/13, about 121.8x |
| 8k (uniform) | 11-12/13 (not measured) |
| 16k (tier) | 10.00/13, about 391x |

Total ratio about 220-245x, still short of 300x; the container is free, not a solution.
