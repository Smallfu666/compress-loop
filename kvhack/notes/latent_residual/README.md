# How KV changes across occurrences of the same token

## Matched results on public data

In [experiment #257](https://github.com/Smallfu666/compress-loop/issues/257#issuecomment-7872883435), `p82tree` kept every position. It paired occurrences of the same token in different contexts, encoded their differences, predicted V from quantized K and corrected the residual error in the decoded KV. We used the same settings for every item and compressed the context before supplying the question.

| Nominal length | Items | Candidate / uncompressed score | P | Packet ratio |
|---|---:|---:|---:|---:|
| 4K | 13 | 11.9 / 12 | 99.17 | 319.31× |
| 8K | 13 | 12.9 / 13 | 99.23 | 308.05× |
| 16K | 13 | 11 / 11 | 100.00 | 304.36× |
| **All** | **39** | **35.8 / 36** | **99.44** | **307.31×** |
| Subset with actual length 4,096–16,384 | 24 | 22.8 / 23 | 99.13 | 306.49× |

The original BF16 caches totaled 55,442,276,352 bytes and the complete serialized packets totaled 180,410,372 bytes. Contest rules exclude fixed parameters. Counting the 86,716,109-byte asset once gives 207.55× for the batch. The slowest item took 8.827 seconds on an H100 80GB.

The team’s original P82 scored 32.8 / 36 on the same items. Grouping by a single token yielded 4 wins, 34 ties and 1 loss, gaining 3 points at a cost of 2,279,166 extra bytes.

![Public scores and packet ratios for P82, p82pair and p82tree on 39 matched pairs](../figures/p82.svg)

On a [separate 13-item development set](https://github.com/Smallfu666/compress-loop/issues/257#issuecomment-7872701786), `p82tree` scored only 12 / 13 (P92.31) at 320.16×. Both sets contained previously used public items. We ran no hidden tests and made no official submission.

### Reproduce p82tree

Use the [tested code revision](https://github.com/Smallfu666/compress-loop/tree/9f595ae936a1508a9a2bcfca744211c8540783e4), [model and data revisions](https://github.com/Smallfu666/compress-loop/issues/257#issuecomment-7872703651) and the team’s [original P82 309× files](https://github.com/Smallfu666/compress-loop/issues/224). Put `compress.py` and `assets.pt` in the same directory. Both files are outside Git. The [driver](conditional.py) checks their SHA-256 hashes. Set `AR_MODEL`, `KVH_DATA` and `AR_P82` (the directory containing both files), then run these commands from the repository root.

```sh
export PYTHONPATH=kvhack KVH_AGNOSTIC=1 KVH_MASKMODE=normal HF_HUB_OFFLINE=1
unset KVH_SDPA KVH_PCA_ASSETS
run=kvhack/notes/latent_residual/run.py
export AR_OUT="$(mktemp -d)"
python -u "$run" --arms p82pair,p82tree,p82 --lengths 4096,8192,16384 --skip 13
env -u AR_MODEL -u KVH_DATA python "$run" --decode
```

Each item uses separate encoder and decoder instances. A separate process replays a synthetic 4,096-position packet for the first configuration. Compare its printed SHA-256 digest with the `expected` field in the first process's `diagnostic` record. The full comparison above replayed `p82pair`. The development run at the same revision put `p82tree` first and its independent decode hash also matched. To repeat that check, use a fresh output directory and `--arms p82tree,p82pair,p82 --lengths 4096 --skip 8`.

## Early dictionary experiments

[Experiment #247 and results by round](https://github.com/Smallfu666/compress-loop/issues/247) · [Compressor](../../solutions/latent_residual.py)

Using the two cross-layer blocks from v17, we standardized and projected K after removing RoPE and V in its original form, applying PCA separately to each. We preserved the first token exactly in BF16. For the remaining positions, we grouped token IDs within the current prefix and quantized each group’s mean vector at step 2.45 to form a dictionary. Each position carries a group index. Even a token that occurs once gets its own row. Decoding requires no source text, model or question.

Different occurrences of a token have different contexts. We compared sending the dictionary alone with also sending a residual for each occurrence. The residual is the original projection minus the **reconstructed quantized dictionary row**. We encoded the two integer matrices separately with rANS, sharing a frequency table across each block of eight adjacent dimensions. Packet sizes include indices, frequency tables, precision flags, the first position and all residuals. We kept every position.

## Paired residuals

[#249](https://github.com/Smallfu666/compress-loop/issues/249) sorted occurrences of each token ID by up to seven preceding tokens, nearest first. For subgroups of sizes p and q, the transform maps vectors x and y to (ax + by, bx − ay), where a = √(p/(p+q)) and b = √(q/(p+q)). An unpaired subgroup advances unchanged. Each group of m positions ends up with one root row equal to the sum divided by √m and m−1 difference rows. The root step stays at 2.45. K and V can use separate steps for the differences. Decoding applies the same transform in reverse level order. The packet size includes the permutation and group sizes.

## [Precision by position](https://github.com/Smallfu666/compress-loop/issues/251)

Weighted mode takes the maximum prefix KVzap score across layers and heads for each position. It selects the requested top fraction and adds the four positions after the first. Selected vectors get a scale factor s = coarse step / 2.45. Other vectors use s = 1. When pairing, p and q become the sums of s² within each subgroup. The root becomes Σ(s²x) / √Σs². Identical vectors still give zero differences. Both roots and differences use the coarse step. After the inverse transform, the decoder divides each row by its s. Packet sizes include each position’s priority flag. With a priority fraction of zero, all positions use the same coarse step.

The `fp32` control sends only the original unquantized PCA coefficients and the first position. It isolates the effect of the fixed projection on generation. Quantization can still raise the generation score.

## [Adjusting the projection with prefix queries](https://github.com/Smallfu666/compress-loop/issues/253)

Only the encoder adjusts K. For each KV head, it takes the four query heads over the last 64 prefix positions or fewer and computes a joint mean square for the two coordinates in each RoPE pair. Equal weights within a pair make the measurement independent of its rotation angle. Multiplying by the squared standardization scales and rescaling to the requested mean weight gives a diagonal matrix W. The user’s question is still unavailable at this point.

For a standardized row x and fixed basis U, the original projection is z = xU. Choose a correction d to minimize ‖d‖² + ‖(x − (z+d)Uᵀ)√W‖². With G = UᵀWU, the solution satisfies d(I+G) = x(WU − UG). We solve one linear system per block and combine the correction and original projection into one matrix. This changes the coefficients to quantize and can change the packet length. The decoder still applies only the original U.

Append a positive mean weight to the three fields of an `h` or `w` configuration, as in `5.5:1:h:1`. Omitting the fourth field preserves the original projection. Checks cover swapping paired coordinates, zero weight and the gradient at the optimum. This approximation ignores covariance between coordinates and may miss the query directions of future questions.

## [Residual entropy coding and rate control](https://github.com/Smallfu666/compress-loop/issues/255)

Sort the weighted transform rows by mean absolute value, pad with zero rows to a multiple of four and split into four equal groups. Within each group, estimate one rANS table per eight adjacent coefficients. Encode all four groups in a single stream and store the permutation in the packet so the decoder can restore row order. At a fixed step of 6.3, the quantized coefficients should match those of `w` mode with the same priority fraction.

For a per-token byte budget, sample corresponding evenly spaced rows from the four groups, up to 384 rows per group. Estimate each table’s entropy from sample frequencies. Values outside ±127 share one symbol and cost an extra 16 bits each. Divide the total bits by the total sampled rows across all four groups and by 8 to estimate bytes per row.

Before searching, reserve 125,000 bytes for the first position and packet overhead, plus 22 bytes per position. Use seven binary search steps between 3 and 9 to choose the quantization step, keeping the relative precision factor at 6.3 / 2.45 for protected rows versus other positions. The budget only guides step selection. All reported sizes use the full serialized length.

## [Predicting V from K with a separate residual](https://github.com/Smallfu666/compress-loop/issues/257)

These experiments used the team’s [frozen P82 309× build](https://github.com/Smallfu666/compress-loop/issues/202). The code and parameters come separately, and the driver verifies both SHA-256 hashes before running. Original P82 quantizes K first, predicts V from the K available to the decoder and sends a separate correction relative to the reconstructed cache. We retained those steps and changed the coordinates of K and V before quantization.

`p82tree` groups positions by the current token. `p82pair` groups by the current and previous tokens. Both use the same pairing and differencing rule within each group. Left-multiplying K and V by the same orthogonal transform commutes with right-multiplication by the linear map from K to V. Integer prediction and reconstruction operate in the transformed coordinates. After decoding the integer symbols, we invert the transform, reconstruct KV at the original positions, then compute and apply the correction. Packet sizes include the permutation and group lengths. Transforming the rows can reduce the efficiency of the existing integer predictor because it relies on neighboring rows.

Use a separate output directory, point `AR_P82` at the original files, unset `KVH_PCA_ASSETS` and use `--arms p82tree,p82pair,p82` in the procedure below. Independently replay the first configuration’s synthetic 4096-position packet. A separate test with 17 distinct positions checks bitwise agreement with the original when no pairs form. Unset `AR_P82` for other experiments. This offline comparison driver cannot serve as a standalone submission.

## Matched comparisons

On the 13-item development set, adding residuals to the dictionary raised P from P24.62 to P75.00 and reduced the packet ratio from 632.45× to 303.24×. Neither the [dictionary results](https://github.com/Smallfu666/compress-loop/issues/247#issuecomment-7871508387) nor the [paired differences](https://github.com/Smallfu666/compress-loop/issues/249#issuecomment-7871745221) can replace the 39-item comparison below. These were public regression tests. We made no submission.

| Configuration on 39 items | Score / 36 | P | Packet ratio | Ratio with asset counted once | P on 24 in-range items |
|---|---:|---:|---:|---:|---:|
| [Dictionary 6](https://github.com/Smallfu666/compress-loop/issues/247#issuecomment-7871645670) | 25.6167 | 71.16 | 352.44× | 223.67× | 75.29 |
| Dictionary 5.25 | 26.8167 | 74.49 | 302.81× | 202.60× | 79.20 |
| [Paired 5](https://github.com/Smallfu666/compress-loop/issues/249#issuecomment-7871890371) | 26.1167 | 72.55 | 301.02× | 201.80× | 79.20 |
| Paired 5.5 | 27.8167 | 77.27 | 326.92× | 213.11× | 78.77 |
| [Weighted 6.3, 15%](https://github.com/Smallfu666/compress-loop/issues/251#issuecomment-7872192740) | 29.4167 | 81.71 | 337.00× | 217.35× | 84.86 |
| PCA only, FP32 | 32.6 | 90.56 | 8.00× | 7.89× | 90.00 |
| [Weighted 6.3, 15% with query correction 0.25](https://github.com/Smallfu666/compress-loop/issues/253#issuecomment-7872414608) | 28.7667 | 79.91 | 335.73× | 216.82× | 82.03 |
| [Grouped entropy coding 475, 25%](https://github.com/Smallfu666/compress-loop/issues/255#issuecomment-7872634939) | 29.6000 | 82.22 | 323.83× | 211.80× | 86.09 |
| Grouped entropy coding 475, 15% | 28.0167 | 77.82 | 326.23× | 212.82× | 79.20 |

Against dictionary 5.25, paired 5.5 had 4 wins, 32 ties and 3 losses and saved 13,500,700 bytes. It scored 0.10 points lower on the in-range subset. Both missed the quality threshold.

Against paired 5.5, weighted 6.3 at 15% had 4 wins, 33 ties and 2 losses and saved 5,076,572 bytes. Even unquantized PCA fell short of P95, possibly because of projection and reconstruction. This control cannot isolate the contribution of any position or layer to the total score.

Adding query correction at 0.25 yielded 3 wins, 33 ties and 3 losses. It cost 0.65 points and 625,088 extra bytes, so the grouped entropy coding experiment retained the original projection.

## Reproduction

Set `AR_MODEL`, `KVH_DATA` and `KVH_PCA_ASSETS` using the [pinned revisions and data setup from #239](../context_ar2/README.md#reproduction). Use a fresh `AR_OUT` directory for every run. The three fields below specify the residual quantization step, priority precision multiplier and whether to send residuals. When the multiplier exceeds one, rank repeated positions by the score predicted from prefix hidden states and divide the step for the top 20% by that multiplier. The same rule applies to every item.

```sh
export PYTHONPATH=kvhack KVH_AGNOSTIC=1 KVH_MASKMODE=normal HF_HUB_OFFLINE=1
unset KVH_SDPA
export AR_OUT="$PWD/../residual-dev"
run=kvhack/notes/latent_residual/run.py
python -u "$run" --arms 6:1:0,6:1:1,7:2.5:1,9:3.5:1 --lengths 4096 --skip 8
env -u AR_MODEL -u KVH_DATA python "$run" --decode
```

For paired residuals, set a fresh `AR_OUT` and replace the `--arms` value with `5:1:h,4:1.5:h,6:0.75:h,3.6:1:h`. The fields are the K step, the V-to-K step ratio and mode `h`.

Weighted mode takes the coarse step, priority fraction and mode `w`. In a fresh directory, run `--arms 6.3:0.15:w,7.2:0.22:w,6.3:0:w,fp32` to compare two priority fractions, the same coarse step without priority positions and the unquantized projection. Unselected singletons also use the coarse step and have no difference row to recover lost precision.

For query weighting, use a fresh directory and run `--arms 6.3:0.15:w:0.25,6.3:0.15:w:1,6.3:0.15:w:4,5:1:h:1`. Compare the first three configurations with `6.3:0.15:w` and the fourth with `5:1:h`.

For entropy coding, use `--arms 0:0.15:a,475:0.15:a,475:0.25:a,475:0.05:a`. The first field gives the byte budget per token, with 0 selecting a fixed step. The second gives the priority fraction. Mode `a` groups rows by magnitude.

Check the decoder’s SHA-256 against `diagnostic.expected` from the first process. The development set has 13 items. For the full comparison, use `--lengths 4096,8192,16384 --skip 13`. Both sets use previously evaluated public RULER items. Rerun the uncompressed model on the same items each round.

P is 100 times the candidate’s total score divided by the uncompressed model’s total. The packet ratio is total raw BF16 bytes divided by total measured serialized bytes. Report the subset with actual prefix lengths of 4,096–16,384 separately, along with the full-batch ratio counting the fixed parameters once. The targets are P above 95 on both sets and a cache compression ratio of at least 300×.
