# C7 cross-layer PCA at every position

[Overview](../../README.md) · [Results](../../RESULTS.md) · [Encoder](../solutions/v17_pca_allpos.py#L332) · [Decoder](../solutions/v17_pca_allpos.py#L385)

The [team handoff](https://github.com/Smallfu666/compress-loop/issues/16#issuecomment-7675273510) and [C7 manifest](../../out/p1_pca145_c7/README.md) identify C7 as the codec behind entry **#1434**. The official record reports **120.2740×**, **P97.5163** and 100% of positions kept. The service did not provide an upload hash.

## From cache to packet

![C7 splits the cache into two blocks of 18 layers. Each block projects 18,432 key and value coordinates to 1,280 and 1,024 components, respectively, before quantization and rANS coding.](figures/c7.svg)

A raw token costs `36 layers × 8 KV heads × 128 channels × 2 streams × 2 bytes = 147,456 bytes`. Dividing by the official ratio gives about 1.20 KiB per token on average. C7 saves position zero, the attention sink, exactly in BF16. Every other position follows the same path.

1. **Align across layers.** Split layers 0–17 and 18–35 into two blocks. Undo rotary position encoding (RoPE) on keys. In each block, concatenate all 18 layers at a given position to form separate 18,432-dimensional key and value vectors.
2. **Project.** Subtract the fitted offsets and divide by the RMS scales. The PCA bases keep 1,280 key and 1,024 value components per block, or 4,608 coefficients per position across both blocks.
3. **Encode.** Divide each coefficient by 2.2204 and round. All-zero columns need only a mode flag. Columns with magnitudes above 127 split into high bits and six low bits. The packet stores the rANS streams, modes, sequence length, steps and first-position cache.
4. **Restore.** Decode the integers, multiply by the step and project back with the same basis. Undo normalization, reapply RoPE to keys, cast to BF16 and restore position zero. The result has all 36 layers and the original sequence length.

For a normalized row `z`, basis `U` and step `f`, the encoder computes `q = round((z U) / f)` and the decoder approximates `z` with `(f q) Uᵀ`. Projection and rounding lose information. The rANS decoder recovers the quantized integers exactly.

## Choosing the basis and step

The [fitting code](../tools/p1_fit.py) uses public training text from WikiText-103, FineWeb-Edu and UltraChat 200K. It excludes RULER, LongBench and MRCR. Each block's covariance matrix yields a basis through eigendecomposition. Each principal component uses INT8 entries and one FP32 scale.

In a [13-example 16K comparison](../../out/p1_pca145_c4/README.md) with key rank 1,280 and step 1.7764, raising the value rank from 768 to 1,024 improved P from 91.54 to 99.23 while lowering the ratio from 123.00× to 111.17×. C7 kept the wider value basis and increased the step to 2.2204.

## Local comparisons during the contest

Each row uses 13 public RULER items at the indicated nominal length with `skip=8`. The full model scored 13 at each length. Tiered variants keep a quarter of positions at high precision.

| Length | Variant | Score | Packet ratio |
|---|---|---:|---:|
| 4K | Uniform step 3.1036 | 12.00 / 13 | 148.04× |
| 8K | Lower tier at K/V ranks 512/256, step 3.0 | 10.22 / 13 | 224.70× |
| 16K | Lower tier at ranks 128/64, step 6.0 | 10.00 / 13 | 382.98× |
| 16K | C8, uniform step 2.5362 | 11.90 / 13 | 138.51× |
| 16K | [S4, full ranks 1,280/1,024, lower tier step 8.0](r4s4-tier-fullrank-lowstep.md) | 11.80 / 13 | 286.6× |

- **Eviction.** When ref20 kept 20% of positions per layer, the union spanned 83.9% to 100% of tokens. Few positions could be dropped across every layer.
- **Rank and precision.** At roughly 205–213× on 16K, rank truncation scored 9.15 versus 10.80 for a coarser step. Coarse quantization zeros small coefficients while retaining large ones across more directions.
- **Routing.** The [experimental router](../solutions/v18_route.py) used uniform quantization on contexts longer than 12,000 with many UUIDs or long numbers, and tiered quantization on other long contexts. It measured 216.15× on 79 local items and was never submitted. The [handoff](https://github.com/Smallfu666/compress-loop/issues/16#issuecomment-7675273510) documents the missing 8K and MRCR coverage.

See the [official records](../../RESULTS.md), [early submissions](submissions.md) and [historical scores](p108/README.md#historical-official-scores). A similar local ratio cannot identify entries #1490 or #1491. The [original research notes](https://github.com/Smallfu666/compress-loop/blob/95d43ec48c3170c18fa1db5ab0f61ab2a4e669f7/kvhack/notes/final-method.md) preserve the parameter search but put some P values in the ratio column.

## Assets and verification

| Artifact | Provenance |
|---|---|
| [C7 source](../solutions/v17_pca_allpos.py) | Byte-identical to the [archived C7 implementation](https://github.com/Smallfu666/compress-loop/blob/c446b216efba59892471cffa7590ba42b59859a2/out/p1_pca145_c7/compress.py). Compare with the [C7 checksum](../../out/p1_pca145_c7/SHA256SUMS). |
| C7 basis | The [C7 record](../../out/p1_pca145_c7/README.md) specifies the [C4 basis](../../out/p1_pca145_c4/SHA256SUMS), 85,845,737 bytes, SHA-256 prefix `49b9dc11`. The file is external to Git. |
| Extended research assets | The [P1-H release](https://github.com/Smallfu666/compress-loop/releases/tag/p1-h-assets-20261213) combines the C4 basis and a KVzap scorer, 90,565,941 bytes, SHA-256 prefix `f1ced1ca`. Only use it for experiments that specify it. |

Compare the two hashes from the repository root without loading a model.

```sh
shasum -a 256 kvhack/solutions/v17_pca_allpos.py
cat out/p1_pca145_c7/SHA256SUMS
```

### Refit a basis with the same dimensions

The fitting script on `main` imports two historical modules. Extract all three files from [one complete snapshot](https://github.com/Smallfu666/compress-loop/tree/c446b216efba59892471cffa7590ba42b59859a2) in a full clone. Prepare the [GPU environment](../README.md), model and public text first. Allow at least 22 GiB of free GPU memory.

```sh
src=c446b216efba59892471cffa7590ba42b59859a2
fit_dir=$(mktemp -d)
git archive "$src" kvhack/tools/p1_fit.py kvhack/solutions/p1_pca.py kvhack/solutions/tcoder.py | tar -x -C "$fit_dir"
python "$fit_dir/kvhack/tools/p1_fit.py" fit --rk 1280 --rv 1024 --assets "$fit_dir/assets.pt"
```

A refit can produce different tensors and serialized bytes. For a local comparison, set `KVH_PCA_ASSETS` to the resulting basis and compare `identity.py` with `v17_pca_allpos.py` using identical model, data and item order.
