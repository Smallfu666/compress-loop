# Context prediction and KV residuals

[Overview](../../../README.md) · [Full results](../../../RESULTS.md#where-the-high-ratio-codec-lost-quality) · [Experiment log](https://github.com/Smallfu666/compress-loop/issues?q=is%3Aissue+label%3Aexperiment)

## Research codec

[Experiment #351](https://github.com/Smallfu666/compress-loop/issues/351#issuecomment-8024632287) measured **667.77× at P93.61** on 39 public RULER pairs. The same `aligned_pair` configuration scored P100 on the separate 13-pair development screen. The main loss was at 8K. The full comparison missed the research target of P >95.

![The encoder predicts from token history and sends keys, value residuals, layout and corrections. The decoder restores the full cache from the packet and fixed assets before the model sees the question.](../figures/architecture.svg)

1. [Predict the context](codec.py). Project two blocks of 18 layers. Estimate their coordinates from the current token class and the classes one, two, four and eight positions back. Save position zero [exactly](anchor.py).
2. [Align residuals](pairing.py). Group equal token IDs, take pairwise sums and differences, then rotate the first-level differences of adjacent matching spans once. Both sides derive this extra rotation from the same permutation and group sizes.
3. [Encode the packet](rates.py). Quantize keys first, predict values from reconstructed keys, then encode the remaining value error. Fit [side corrections](side.py) and [channel calibration](recall.py) within 244 serialized bytes per position. The encoder compares calibration steps on two sets of prefix excerpts before accepting one.
4. [Decode independently](confirm.py). Reverse the transforms, restore position order and apply the transmitted corrections. A separate process checks sample cache hashes using just the packet and fixed parameters.

### Reproduce the frozen comparison

Use [the measured revision](https://github.com/Smallfu666/compress-loop/tree/c9448106cb130e68bea0a72b7d26b2b0a23c0851), the [pinned public data and model](../context_ar2/README.md#reproduction) and the [external P82 files](../latent_residual/README.md#reproduce-p82tree). Set `AR_MODEL`, `KVH_DATA` and `AR_P82` to their respective directories. The matching `params.pt` and `predictor.pt` must sit in the parent of `AR_P82`. These files are external and [the driver](confirm.py) checks their hashes. A source checkout alone cannot replay this result.

Run from the repository root with exactly one CUDA GPU visible. Each phase uses a fresh output directory. The second process in each phase has no model or data path. The recorded environment used an H200, CUDA 12.6, PyTorch 2.12.1+cu126 and Transformers 5.12.1.

```bash
export PYTHONPATH=kvhack KVH_AGNOSTIC=1 KVH_MASKMODE=normal HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset KVH_SDPA KVH_PCA_ASSETS
run_dir=$(mktemp -d)
for part in short long; do
    export AR_OUT="$run_dir/$part"
    python -u -m notes.lag_pq.confirm "$part" --arm aligned_pair
    env -u AR_MODEL -u KVH_DATA python -u -m notes.lag_pq.confirm replay --arm aligned_pair
done
```

The short run covers 4K and 8K, the long run 16K. For each length, the driver captures the first packet with accepted calibration and the first fallback when available. All five captured packets matched in [the frozen run](https://github.com/Smallfu666/compress-loop/issues/351#issuecomment-8024632287).

### Final experiment and stopping point

[#399](https://github.com/Smallfu666/compress-loop/issues/399) used [two earlier value layers](depth_key.py) to predict key residuals. Its 646.96× and P90.38 on 13 pairs stopped it at development. Later studies kept the aligned packet and spent extra bytes on selected corrections.

In [#565](https://github.com/Smallfu666/compress-loop/issues/565), the encoder accumulated errors in attention outputs across layers. It held queries fixed and [exchanged value corrections](depth_path.py) to reduce cumulative error for both full and distant attention. A swap replaced an existing correction at the same cost. The decoder reused [the parent format](joint_selection.py). All 39 answer scores tied the parent despite smaller errors.

To replay this comparison, use [revision 5d2f508](https://github.com/Smallfu666/compress-loop/tree/5d2f508a707660beaa0a107683917b1beaa98e76), a fresh output directory and the prerequisites above. Replace both occurrences of `--arm aligned_pair` with `--arm depth_path`. The [final confirmation](../../../RESULTS.md#final-confirmation) reached 632.01× at P93.89. The two subsequent candidates stopped at the development screen. Research closed on 31 December 2026.

## Original 240-byte pilot · [#262](https://github.com/Smallfu666/compress-loop/issues/262)

The sections below follow the earlier experiments in chronological order. Each section describes its own packet budget and controls.

This offline extension to [#257](../latent_residual/README.md) uses the same frozen P82 pair. It has no access to the question during compression. Every position is retained. The first BF16 KV is exact.

The first 8,192 WikiText-2 train tokens define a shrunken dictionary of 64 features per low-16-bit token class. The next 8,192 fit ridge regression on the current class and lags 1, 2, 4 and 8. A current-token mean cancels out of all within-token Haar differences. Preceding tokens can differ. The diagnostic measures the fraction of detail energy left after this prediction on a fourth window.

The third 8,192 tokens fit 256-centroid product quantizers on the transformed residuals. Each row gets 96 K indices, 32 V indices and two FP16 scales. V is conditioned on reconstructed K. The decoder restores the predicted coordinates and accounts for the K contribution already included in the V predictor.

After decoding the main packet, the encoder projects the remaining error into the frozen 384 side coordinates. Each position gets one to four leading groups of 96 two-bit coefficients. Extra groups go to the largest remaining squared tails in projected space. This criterion ignores quantization and attention sensitivity. The packet includes the two-bit group counts, value tables, permutation, group sizes, class labels and sink. Below 2,106 positions the minimum allocation can exceed 240 bytes per token.

## Reproduction

Use the pinned model, data and environment from [#239](../context_ar2/README.md) and the external `AR_P82` directory from [#257](../latent_residual/README.md). Only the 4096 RULER parquet and WikiText-2 train parquet are needed. Use a fresh output path.

```sh
export PYTHONPATH=kvhack KVH_AGNOSTIC=1 KVH_MASKMODE=normal HF_HUB_OFFLINE=1
unset KVH_SDPA KVH_PCA_ASSETS
export AR_OUT="$PWD/out/diagnostic"
mkdir -p out
python -u -m notes.lag_pq.run
env -u AR_MODEL -u KVH_DATA python -u -m notes.lag_pq.run --decode
```

The second process reads the saved packet and fixed assets and compares the reconstructed BF16 cache hash. The diagnostic uses WikiText-2 tokens 24,576–28,671. The paired quality test uses the unchanged harness and identity on 13 previously used 4K RULER items (seed `kvh`, skip 8). Report aggregate serialized bytes and P, the actual-length subset, and the cost of counting both fixed files once. The pilot cannot establish generalization.

## Quality controls

The [pilot](https://github.com/Smallfu666/compress-loop/issues/262#issuecomment-7939317164) scored 1/13 against 13/13, or P 7.69 at 625.53×. The standalone diagnostic decoded identically. To separate main-code quantization from residual truncation, reuse its exact trained file and change only the two factors below. All four arms use the same 13 questions with a fresh identity reference.

```sh
AR_OUT="$PWD/out/controls" python -u -m notes.lag_pq.run --controls "$AR_OUT/params.pt"
```

| Arm | Main coefficients | Side coordinates |
|---|---|---|
| pq | Product codes | Adaptive 96–384 |
| pq4 | Product codes | All 384 |
| fp32 | Unquantized projected innovations | Adaptive 96–384 |
| fp32_4 | Unquantized projected innovations | All 384 |

The three diagnostic arms relax the packet budget. All retain projection error and two-bit side quantization. The adaptive arms use the same group-count budget and recompute priorities from the error of their own decoded main stream. See [#262](https://github.com/Smallfu666/compress-loop/issues/262) for results.

## Separating K and V quantization

[#265](https://github.com/Smallfu666/compress-loop/issues/265) pairs the two mixed arms below with `pq`, `fp32` and identity. Use the saved pilot parameters and a fresh output directory.

```sh
AR_OUT="$PWD/out/split" python -u -m notes.lag_pq.run --split "$AR_OUT/params.pt"
```

| Arm | Projected K | V innovation | Main bytes per body position |
|---|---|---|---:|
| pq | 96 indices | 32 indices | 132 |
| k_only | 96 indices | 1,024 FP32 coefficients | 4,194 |
| v_only | 2,048 FP32 coefficients | 32 indices | 8,226 |
| fp32 | 2,048 FP32 coefficients | 1,024 FP32 coefficients | 12,288 |

Main bytes include one FP16 scale per quantized stream. The measured packet also includes the first position, metadata and adaptive residuals. Each arm computes the V innovation from its own reconstructed K and selects side groups from its own reconstruction errors. The V codebook was fitted with quantized K. The mixed arms have different byte costs and measure sensitivity of this particular codec. They cannot establish a universal priority for K or V.

## Scalar keys and residual allocation

[#265](https://github.com/Smallfu666/compress-loop/issues/265) lost eleven points when K was quantized. [#267](https://github.com/Smallfu666/compress-loop/issues/267) replaces K product codes with signed scalar symbols and rANS. Eight adjacent transformed coordinates share a histogram. The search estimates entropy, checks the actual rANS tensors, and coarsens the step if necessary. V keeps its 32 product codes and uses the received K to form its innovation. Spare bytes pay for more groups of the error measured after decoding.

| Arm | Packet target in B/position | K step | Reserved side groups per position |
|---|---:|---|---:|
| scalar | 244 | Uniform | 1 |
| query | 244 | Prefix-weighted | 1 |
| side2 | 244 | Prefix-weighted | 2 |
| wide | 344 | Prefix-weighted | 2 |

The encoder averages squared prefix queries across the last 64 positions, grouped query heads and pairs of rotary coordinates. Each projected K direction receives the sum of this energy times its squared synthesis coefficients and squared channel scales. Before rounding, multiply by the square root of relative sensitivity clipped to [0.5, 2]. The FP16 factors travel in the packet. This diagonal proxy ignores cross-channel covariance, attention probabilities and future questions.

The method draws on [KVTC](https://arxiv.org/abs/2511.01815), [KVQuant](https://arxiv.org/abs/2401.18079) and the attention-weighted distortion objective of [AATC](https://arxiv.org/abs/2608.14191). The byte target applies to this panel. The fixed sink and minimum stream allocation can exceed it on short inputs. The driver checks the full serialized size on every item.

Use the original trained file and a fresh directory. Both commands use the fixed P82 pair. The second process needs only the saved packets, expected hashes and fixed assets.

```sh
params="$AR_OUT/params.pt"
export AR_OUT="$PWD/out/rates"
python -u -m notes.lag_pq.run --rates "$params"
env -u AR_MODEL -u KVH_DATA python -u -m notes.lag_pq.run --replay-rates "$params"
```

## Correcting quantized key amplitudes

[#269](https://github.com/Smallfu666/compress-loop/issues/269) keeps the quantized K symbols of the query-weighted arm in [#267](https://github.com/Smallfu666/compress-loop/issues/267). Use a new output directory and add `--corrections` to both commands above. The driver checks the full wire against 245 bytes per position.

* `regression` fits each Haar coordinate to its reconstruction. For original x and restored z, the multiplier is their dot product divided by the squared norm of z. `energy` uses the ratio of their norms. Both clamp gains to [0.625, 1.375], keep zero columns unchanged and fold the gain into the existing FP16 synthesis divisor. V innovations and side corrections follow the updated K.
* `probe` uses the prefix's last 64 query positions. For each KV head, it chooses a multiplier on decoded non-sink K by minimizing attention cross-entropy to the original over the first 48 query positions. Only keys before the last 256 positions enter the fit. A head reverts to identity unless the last 16 positions improve. The packet pays for 288 FP16 multipliers. The decoder applies them after the side correction and leaves V unchanged.
* `combined` runs regression and then the probe. These prefix-only estimates do not guarantee improvement on a later question. The cross-entropy calculation uses FP32 before the final BF16 rounding.

## Selecting residual groups independently

[#271](https://github.com/Smallfu666/compress-loop/issues/271) reuses the K and V streams of `query`. Each 96-coordinate group costs 24 bytes. For the projected error x and its actual two-bit reconstruction z, transmitting one group instead of omitting it reduces squared error by `sum(z * (2*x - z))`. Send the largest positive reductions across all groups and positions. Four presence bits replace each two-bit count. Deduct the extra bitmap bytes from the available group budget. The measured packet must fit 244 bytes per position. Group selection optimizes the projected error only.

Add `--marginal` to both rate commands for one paired arm and independent replay. For a time-limited candidate-only run, add `--defer-reference` to the encoding command only. It records null references and no P. Pair all 13 items offline with a prior identity run only after checking the complete item hashes, lengths, original sizes, protocol, model, data and software versions. This screen uses the identity measurements from #269.

## Single-row attention updates

[#273](https://github.com/Smallfu666/compress-loop/issues/273) uses the same K and V streams and independent group mask as #271. The reference for ranking is the decoded main stream plus the side means. For a residual group on one row, round the candidate K and V to the transmitted precision. Let p be the original attention probability of that row in the reference, o the reference output, and s the change in the scaled query-key dot product. Define u = p expm1(s), a = u / (1 + u), b = p exp(s) / (1 + u). The exact output change for this single row is

    d = a (v - o) + b Δv

The reduction in squared output error is `2 (target - o) · d - ||d||²`. Sum it over affected heads and queries. To retain coverage of positions unseen in the probes, mix the projected gains with the new gains after equalizing their sums of absolute values. The output contribution is 25% for `blend` and 90% for `output`. Separate group gains do not include interactions when several rows change together.

Use `--attention` on both rate commands to run `marginal`, `blend` and `output`. For only the 4,096-token WikiText diagnostic, add `--diagnostic-only` on the encoding command. It skips the RULER panel and reports no P. The program checks the single-row formula against direct softmax recomputation for K, V and joint changes, then measures actual output NMSE over all heads after decoding. Both measurements attend to the prefix before the last 64 positions. Ranking uses every fourth query from the first 48 of those 64. The last 16 are excluded from the new scoring rule. The fixed main quantizer still estimates channel energy from all 64 queries, so this check does not measure unseen questions.

The [13-pair comparison](https://github.com/Smallfu666/compress-loop/issues/273#issuecomment-7944668667) measured 614.52× for all three. P was 83.08, 83.85 and 75.00 respectively. The strongest output weighting scored lowest despite the smallest diagnostic output error.

## Exact first position and joint K/V feedback

[#275](https://github.com/Smallfu666/compress-loop/issues/275) uses the 25% blend and 244 bytes per position throughout. Add `--joint` to both rate commands for four paired arms and independent diagnostic replay. Keep the saved `reference.pt` with the existing fixed files. Its full serialized size is charged once to every arm in the fixed-file comparison.

| Arm | First position | K symbols |
|---|---|---|
| blend | Original BF16 | Nearest |
| anchor | Lossless difference | Nearest |
| feedback | Original BF16 | Joint feedback |
| coupled | Lossless difference | Joint feedback |

The fixed first-position predictor comes from an ordinary user message containing 256 WikiText training tokens. Encode the bitwise XOR with that tensor using zlib, falling back to the original tensor if smaller or equal. Verify exact bits on every encode. Any saved space goes back to the main packet budget. A different prefix or chat format can reduce or eliminate the savings.

Feedback first decodes the main packet. Let E and F be its K and V residuals in standardized coordinates after undoing RoPE on K. Keep the V innovation symbols fixed. A K edit d changes the two reconstructions by dU and dP, with U the key synthesis basis and P the value predictor. In the Haar domain the change in squared error is a reduction of

    2 d · H(E Uᵀ + F Pᵀ) − d (U Uᵀ + P Pᵀ) dᵀ

H acts on the rows. Test a single quantization step in the improving direction of each coordinate. Select up to 16 positive individual gains per row and reject the entire row update if the joint expression is nonpositive. Repack the actual integer symbols. If the extra bytes consume more than half the budget for optional side groups, try 4 edits, then 1, then keep the original stream. Decode the result again before computing the side correction. The expression is a local proxy before final BF16 rounding and side allocation. A positive gain need not improve answer quality.

## Correcting the full-space residual

[#277](https://github.com/Smallfu666/compress-loop/issues/277) reuses the exact first position and main stream of anchor. Add `--moments` to both rate commands in a fresh output directory. The six profiles are fixed before evaluation.

| Profile | Post-decode correction to non-first positions |
|---|---|
| anchor | None |
| key_mean | Mean K residual in pre-RoPE space |
| value_mean | Mean V residual |
| both_mean | Both means |
| moments | Both means and centered RMS per head |
| response | V shift fit to prefix attention outputs, regularized toward the mean residual |

For original x and reconstructed y, send the bias `mean(x) - g mean(y)`. The gain g is one except for moments, which uses the ratio of centered norms clipped to [0.75, 1.5]. Rotate the K bias to each position when adding it. Each stream stores 128 signed four-bit offsets, one FP16 step and one FP16 gain per KV head, or 19,584 bytes across 36 layers. The encoder serializes a full packet with matching table shapes, removes low-ranked 24-byte side groups if necessary, then measures residuals on that trimmed reconstruction. The harness checks the actual final size against 244 bytes per position through the paired driver.

For response, the first 48 of the last 64 prefix queries attend only to positions preceding those 64. A constant V shift b changes output by m b, where m is the decoded attention mass outside position zero. Given output residual e and mean V residual u, minimize the sum of squared errors `||e - m b||²` plus `λ ||b - u||²`. Pool the four query heads per KV head and set λ to one eighth of the number of queries. The last 16 positions are excluded from this fit, but the main key quantizer still uses them. No future question is available to the encoder.

## Projection and finite-rate controls

[#279](https://github.com/Smallfu666/compress-loop/issues/279) uses `--separate` on both rate commands. Only anchor is a compression candidate and gets a saved diagnostic wire and independent replay. Six diagnostic controls each send the complete materialized BF16 cache. They do not compete on rate.

Let X be the original, A the frozen reconstruction with FP32 main and all 384 floating side coordinates, and C the anchor reconstruction. A keeps the intermediate and final BF16 casts. The projection control returns A. The coding control returns X + (C − A), computed in FP32 then rounded to BF16. The project_k and project_v controls use only that component of A and the other original stream. The coded_k and coded_v controls do the same with C. These substitutions isolate differences at the cache interface. C also changes the K-conditioned V predictor and residual selection, so C − A includes their interactions. Answer scores need not add or vary monotonically with reconstruction error.

## Learning the remaining value error

[#281](https://github.com/Smallfu666/compress-loop/issues/281) follows the stream substitutions in [#279](https://github.com/Smallfu666/compress-loop/issues/279#issuecomment-7963108977). With original V and coded K the control scored 13/13. Original K and coded V scored 12/13. These controls transmitted entire caches.

Add `--value-basis` to both rate commands in a fresh output directory. Keep `value.pt` with the other fixed files. For each of the first three WikiText training windows, decode anchor and divide its non-first V errors by the frozen channel scales. Compute a randomized uncentered SVD of the combined 24,573 by 36,864 matrix. Keep 192 right singular vectors with int8 entries and an FP32 step per vector and KV head. In this decoded basis, estimate a coefficient vector per recurring low-16-bit token class as the sum divided by the count plus two. Quantize those estimates to int8 with one scale per class. Unseen and singleton classes contribute zero.

| Profile | Coefficients beyond anchor |
|---|---|
| anchor | None |
| lexical | Class estimate from transmitted labels |
| v16, v48, v96 | First 16, 48 or 96 coefficients of the measured value residual |
| lexical48 | Class estimate plus the first 48 coordinates of its error |

For r transmitted coordinates, the two-bit code costs r/4 bytes per non-first position and 8r bytes for four FP16 levels per coordinate, plus serialization. Reuse the measured-size reservation from #277 before fitting these coefficients. Removing original side groups can affect K as well as V. The first position and K main symbols are unchanged. Charge the entire saved predictor once to every fixed-file comparison. Rebuild the predictor only from training data, never the diagnostic window, task identities or evaluation examples.

The [paired result](https://github.com/Smallfu666/compress-loop/issues/281#issuecomment-7963596502) peaked at P92.31 and 604.41× for both 48-coordinate variants. At 96 coordinates, the last-16 attention output NMSE dropped to 0.3292 but P fell to 84.62.

## Weighting value errors by their projected output

[#283](https://github.com/Smallfu666/compress-loop/issues/283) uses `--projected` on the two rate commands. Keep `projected.pt` for replay. Only training reads the model's output projections. The calibration prefixes are the same three WikiText windows as in #281.

For each KV head, use the final 64 queries and decoded keys preceding those 64 positions. Keep the first position in the softmax, then exclude it from the error calculation. The four query heads sharing the values have attention matrices Aⱼ and output projection blocks Wⱼ with shape 4096 by 128. Use the raw value error E on the same non-first key positions. Average the following two matrices separately over the three windows.

    C = Eᵀ E / rows(E)
    G = Σⱼₖ ⟨Aⱼ, Aₖ⟩ Wⱼᵀ Wₖ / 64

With common second moment C and zero cross-position second moments, the predicted squared contribution is tr(CG). Also measure the actual squared norm of Σⱼ Aⱼ E Wⱼᵀ divided by 64. Report how much actual energy falls in the highest 29 and lowest 144 heads by predicted contribution. This ignores other heads' interactions and changes to the keys.

Add a diagonal ridge of 0.0001 times the mean diagonal of C with a floor of 1e-10 on the mean. Write the regularized matrix as LLᵀ. Pool the eigenvalues of LᵀGL across all heads. For each selected eigenvector u, send a two-bit quantization of E L⁻ᵀ u and reconstruct along (Lu)ᵀ. The fixed file stores the selected head indices, both FP32 basis rows for each direction and the head ordering. Profiles out16, out48 and out96 use the same wire budget and group trimming as #281. The top29 and bottom144 controls replace just those heads' V with originals after decoding anchor. They pay for the entire materialized cache and only test the ranking.

## Predicting the remaining error from a decoded cache

[#285](https://github.com/Smallfu666/compress-loop/issues/285) uses `--predict-values` on both rate commands and saves `predictor.pt`. The decoder reanalyzes the reconstructed anchor cache using the frozen K and V bases. This gives 3072 features per non-first token. The encoder and decoder preserve every anchor side group. The new decoder can apply either of two fixed corrections to the unchanged anchor packet.

Fit on the first two 8192-token WikiText windows. Standardize the features and append a constant to make X. Let Y be the remaining V error divided by the original channel scales, and n the number of non-first rows. Factor XᵀX/n + 0.1 I = LLᵀ with no penalty on the intercept. Compute the leading 192 singular directions U, S, V of L⁻¹ XᵀY/n. The reduced-rank ridge prediction is X L⁻ᵀ U S Vᵀ. Store the left map in FP16, the right map in int8 with FP32 scales per direction and head, and the input mean and scale in FP32.

* `direct` adds this prediction in standardized coordinates. `calibrated` scales it using fixed per-head gains fitted on the third training window. The diagnostic checks that both share the byte-identical anchor wire.
* `head_gain` fits 288 FP16 gains on the current prefix and sends them. `joint_gain` then fits one additional FP16 gain per non-first position. For prediction d and target e use the dot product divided by the squared norm of d, clipped to [0, 2]. These gains use only the prefix and are included in the measured packet.

The fourth WikiText window provides a separate check of the standardized V error, output error and decoder hash. The model and training windows are unavailable during replay. A reduction in error on these windows does not establish answer quality.

## Pairing similar KV innovations

[#287](https://github.com/Smallfu666/compress-loop/issues/287) uses `--pairing` on both rate commands. Place the [#285](https://github.com/Smallfu666/compress-loop/issues/285#issuecomment-7964483934) predictor next to `params.pt` before running. The driver checks its SHA-256. All new modes decode with the calibrated decoder. Only the encoder chooses the permutation. No new decoding tables are needed.

Start with the 3072 projected K and V coordinates minus the lag prediction, before subtracting the received K contribution from V. For each segment choose the coordinate with the widest range. Stably sort by that coordinate and split at the largest power of two strictly below the segment length. Recurse down to pairs. This aligns the splits with the bottom-up Haar merges, including incomplete final groups. The encoder sends the existing permutation and lengths in full.

* `same_token` refines the permutation within the original token partitions.
* `single_tree` keeps the original lexical permutation but combines all partitions, allowing different tokens to share a parent.
* `spatial_tree` applies the geometric ordering to the single tree.

When group membership is fixed, root energy is invariant to within-group permutations and so is total detail energy. Use that fraction as a consistency check. Compare the first level's fraction of squared energy and mean absolute transformed coefficient to check how well the permutation concentrates the signal. Use measured packet sizes and paired scores to judge the codec.

## Fitting sparse value updates to prefix responses

[#289](https://github.com/Smallfu666/compress-loop/issues/289) uses `--response-maps` on both rate commands. Put the frozen [#285](https://github.com/Smallfu666/compress-loop/issues/285#issuecomment-7964483934) `predictor.pt` next to `params.pt`. It compares anchor, calibrated, from_v, from_k, either and weighted. All four new profiles wrap the calibrated packet and preserve its side groups.

For each KV head, let P be attention on decoded keys and E the original attention output minus the calibrated output. Use only prefix queries from the last 64 positions, attending to the earlier prefix. Include position zero in both softmax denominators. Leave position zero and the final 64 positions unchanged. For F equal to the remaining decoded V or post-RoPE K, use the frozen P82 rank-one fitter to predict E from P[:, 1:] F on the first 32 query positions. Two FP16 vectors a and b define the change to the eligible values as (F a) bᵀ. Keys stay fixed.

The weighted variant instead fits per-position value errors from either source. Weight each position by its total decoded attention mass across the four query heads and 32 fitting positions. If rᵢ is a remaining value error and wᵢ its mass, Jensen's inequality gives ∑ⱼ ‖∑ᵢ Pⱼᵢ rᵢ‖² ≤ ∑ᵢ wᵢ ‖rᵢ‖². Require this bound to decrease after BF16 rounding. It covers the value component at fixed probabilities, so the actual response must still improve with the original and decoded keys.

Measure the decrease in squared output error after rounding the new values to BF16. Rank by the smaller of half the fitting gain and the gain on the next 16 query positions. Require both to be positive. The either profile chooses the better source for each head. The final 16 query positions stay out of map selection, although the base quantizer uses all 64 for its key weights.

Each map adds a signed 16-bit head/source index and 512 bytes of factors. Binary search the largest prefix of the ranking that fits the serialized budget including tensor headers. Short inputs may already exceed the budget before a map can be added. On the diagnostic, check the inner packet byte-for-byte against calibrated and replay in a separate process without model weights or prefix queries.

## Matching the value quantizer to reconstructed keys

[#292](https://github.com/Smallfu666/compress-loop/issues/292) uses `--innovation-fit` for both rate commands with the same #285 predictor. The old V book learned the residual after subtracting a prediction from product-quantized K. The deployed codec instead transmits scalar K with entropy coding. Use the third WikiText train window [16384,24576) to train two replacement books. Reset the seed to 292 before each fit so both draws select the same initial rows. `pq_seed` uses the original K scheme, while `matched` uses the deployed one. Each decoder loads one parameter bundle of the original size. The replay command reads the replacement bundles under `$AR_OUT/books`.

For a row of V residuals r and the concatenated selected centroids c, the least-squares scale is ⟨r,c⟩ / ⟨c,c⟩. Round to FP16, reassign the 32 indices once and accept the new row only if its reconstructed error strictly decreases. Keep the original for zero energy or invalid scales. `row_refit` uses the original book and `matched_refit` uses the new one. Compare both with anchor and calibrated. The packet still carries 32 indices and one FP16 scale for each row. Side corrections are selected again from the new reconstruction, so lower innovation error does not guarantee lower final V error or higher P.

## A separate entropy stream for V

[#294](https://github.com/Smallfu666/compress-loop/issues/294) uses `--value-rans` for encoding and replay with the #285 predictor. Quantize the 1024 conditional V coordinates in Haar space with a shared scalar step. Code the integer symbols using rANS with a histogram per eight adjacent coordinates. Repeated small coefficients can share probability mass at zero. This replaces the 32 product indices and one FP16 scale per non-first row.

The V stream in `v18`, `v34` and `v50` reserves 18, 34 and 50 bytes per row, respectively, with an 8192-byte minimum. Increase or decrease the K budget by the difference from 34 bytes. Leave unused V bytes unspent. The full serialized packet determines the ratio. Only the 34-byte arms hold the main K stream fixed against calibrated on the diagnostic. The selected side corrections can change.

`centroid34` fixes the same integers q as `v34` and tries the single reconstruction step ⟨q,V⟩ / ⟨q,q⟩ across the packet. Keep the old step if the new one is nonpositive or fails to reduce error. The decoder receives just the accepted step. Verify identical V symbols on the diagnostic and replay all six profiles without the model.

For the [pre-registered 4K replication](https://github.com/Smallfu666/compress-loop/issues/294#issuecomment-7986293281), add `--replicate` to the `--rates --value-rans` command and use a fresh output directory. The driver checks the 13 item hashes at skip 2 against the original skip 8 panel. Report v50 as the primary candidate regardless of how the other arms rank. The item hashes cover the full examples, so background text can still overlap. Both panels are public.

## Sparse value corrections from prefix logit gradients

[#296](https://github.com/Smallfu666/compress-loop/issues/296) uses `--prefix-distill` on both rate commands with the frozen #285 files. All three new arms retain the complete centroid34 packet. A correction targets one position and one KV head. Pay four bytes for its index, two for the mean absolute residual and sixteen for 128 signs. Exclude the first and final 64 positions. Rank proposals after rounding the scale to FP16 and the changed value to BF16. Use the actual serialized size to fit the remaining budget.

* `error_v` ranks by the reduction in squared value error.
* `tail_kl` uses the last 64 tokens of the prefix as a continuation of its earlier cache.
* `spread_kl` instead appends eight evenly spaced eight-token excerpts from that earlier prefix.

For the last two variants the encoder runs the frozen model with the original and decoded caches. Minimize the mean KL divergence from the original next-token distributions to the decoded ones at those 64 queries. Rank each candidate change Δv by −⟨∇ᵥ KL, Δv⟩. Recompute KL for the actual selected corrections and discard them together if KL does not decrease. These probes are reused for acceptance, so their loss measures fit only. No question is available. The decoder consumes indices, scales and signs without a model or gradients.

## Conditional levels for frequent scalar symbols

[#299](https://github.com/Smallfu666/compress-loop/issues/299) uses `--conditional-levels` on both rate commands. Start with the `v50` reservation. For each group of eight adjacent coordinates, estimate the mean absolute coefficient in step units separately for integer magnitudes 1 through 4. Store each level in FP16 and apply the original sign. Reconstruct zero and larger symbols on the original grid. The conditional mean minimizes squared error for the fixed assignments before rounding.

Compare levels on K only, V only or both with `v50`, calibrated and anchor. The K table costs 2048 bytes and the V table costs 1024 bytes before serialization headers. Both count in the actual packet. Check the same K integer stream, weights and step as `v50` on the WikiText diagnostic. Changing K reconstruction also changes the V prediction, so only the V-only comparison requires identical V symbols.

## Conditioning entropy tables on residual magnitude

[#301](https://github.com/Smallfu666/compress-loop/issues/301) uses `--residual-bands` on both rate commands and the same frozen files as #294. For each of the two streams separately, sort the Haar rows by mean absolute coefficient. Give each band up to ⌈rows / 4⌉ positions and store two bits of band ID per original row. Stable grouping by ID recovers the row order within each band. Zero-pad the final group and interleave the four bands as columns so the unchanged rANS coder learns a separate histogram per band and eight coordinates.

* `band_repack` preserves the K and V integers, steps and side groups of v50. Only switch a stream if its saving after labels exceeds 512 bytes for serialization overhead. Check the decoded integers for every switched stream and compare the full diagnostic BF16 cache hash.
* `band_v` uses the same lossless K repack. Search for a new V step within the original V reservation, charging for band IDs.
* `band_joint` performs both step searches in the banded layout. Form V innovations using the keys received by the decoder. The remaining K budget determines the number of side groups.

Compare all three with anchor, calibrated and v50. The measured packet includes all tables, IDs and tensor headers. A rate gain from repacking preserves any quality loss already present in v50.

## Exact repairs for frequently read rows

[#303](https://github.com/Smallfu666/compress-loop/issues/303) uses `--exact-repairs` on both rate commands. Start with the complete #301 `band_repack` reconstruction, including the learned V prediction. An exact repair replaces a single key or value for one layer, head and position. Send the original 128 BF16 elements and an int32 index. Rank by the squared change in attention output from that replacement alone, summed over the four grouped query heads and first 48 of the last 64 prefix queries. They attend to earlier rows including the exact first position. Leave position zero and the final 64 rows untouched.

For values, the change is pᵢ Δvᵢ, so the score is ‖Δvᵢ‖² ∑ⱼ pⱼᵢ². For keys, use the single-row formula from #273 with Δv = 0 and the current decoded output as target. Negating the gain gives the squared change. This criterion can overestimate the benefit of several simultaneous corrections, especially when their errors cancel.

Compare `exact_k`, `exact_v` and the pooled ranking `exact_mix` with `band_repack`. Fit the largest prefix of each ranking that fits after serialization. Each diagnostic checks the embedded packet against the control byte for byte. Replay requires only the fixed files and the packet.

## Joint calibration from prefix continuations

[#305](https://github.com/Smallfu666/compress-loop/issues/305) uses `--prefix-affine` on both rate commands. Keep the complete #301 packet and the frozen #285 predictor. The encoder takes the final 64 tokens out of both the original and reconstructed caches, then feeds those tokens through the frozen model. Minimize the mean forward KL divergence from the original next-token distributions to the reconstructed distributions.

`kv_gain` fits one K and one V multiplier per layer and KV head, shared across all non-first positions before the final 64. `kv_affine` adds one V shift vector per head in units of the decoded head RMS. Initialize at identity and take eight negative gradient-sign steps with sizes 0.016, 0.012, 0.008 and 0.004, each twice. Only the correction parameters are optimized.

Send FP16 gains and, for the second arm, a signed int8 shift with one FP32 scale per head. Test the rounded correction both on the fitting continuation and on the concatenation of eight earlier eight-token excerpts. Accept only when both divergences decrease and the measured packet fits. This second probe uses the same prefix and participates in selection. It cannot establish generalization. The decoder uses the stored parameters without a model.

## Predicting V residuals from nearby decoded rows

[#307](https://github.com/Smallfu666/compress-loop/issues/307) uses `--contextual-values` with both rate commands. Each arm keeps the #301 packet. Regenerate three WikiText training caches and decode each through the side correction before applying any learned V correction. The target is the remaining standardized V error. Fit the #285 rank-192 ridge estimator on the first two windows, then estimate gains on the third. Reset the SVD seed to 307 for each estimator.

* `matched_now` uses the 3072 current features. The training quantizer now matches the deployed K and V packets.
* `neighbors` appends the previous and next decoded rows, keeping the first 512 K and 256 V coordinates from each of the two blocks in each neighbor.
* `interactions` instead appends elementwise products of the corresponding current and neighboring features after standardizing them within each prefix.

The future neighbor lies inside the received prefix. Missing rows contribute zero, and no position crosses a training window boundary. Save one predictor per variant in the diagnostic directory. Only its own predictor counts toward each variant's fixed size. Check byte-identical diagnostic packets and unchanged keys, then measure paired performance on the original 13 items.

## Calibrating channels with repeated spans

[#309](https://github.com/Smallfu666/compress-loop/issues/309) uses `--copy-calibration` on both rate commands. Preserve the #301 packet. Exclude the first and final 64 positions from the correction. Split the remaining positions into 16 equal bins and take the first eight tokens of each bin. Concatenate even bins for fitting and odd bins for checking. The model reads each sequence after the cache ending 64 positions before the end of the prefix. Both sequences repeat material in that cache.

For the last four tokens of each span, compute the log probability of the next observed token with the original and reconstructed caches. Minimize the mean squared positive part of the original minus reconstructed log probability. Starting at identity, take six signed gradient steps of 0.04, 0.03, 0.025, 0.02, 0.015 and 0.01. Each layer, head and channel has its own gain shared across positions. Compare values only (`copy_v`), keys only (`copy_k`) and both (`copy_both`).

Round offsets to multiples of 0.02 with four bits per channel. Send the correction only if the serialized packet fits and both losses fall strictly after rounding. Prefixes shorter than 193 tokens skip calibration. Checking spans participate in selection, so reduced loss on them does not establish performance on future questions. Replay uses only the packet and fixed parameters.

### Frozen confirmation

The [13-pair screen](https://github.com/Smallfu666/compress-loop/issues/309#issuecomment-7997841454) selected only `copy_both` at 650.65×, P100. The screen uses development items. Keep the predictor and params files next to the frozen P82 directory. With the same environment, run the following for `short` (4096 and 8192) and `long` (16384), with a fresh output directory for each.

```sh
python -u -m notes.lag_pq.confirm short
env -u AR_MODEL -u KVH_DATA python -u -m notes.lag_pq.confirm replay
```

Each length uses skip 13, one per task, with a new identity evaluation. Capture the first accepted and first fallback packet if present per length. The harness measures the packet and inference before saving the sample. Replay in a new process compares the complete BF16 cache hash. Combine all 39 scores and serialized sizes by sums, then repeat on actual prefix lengths in [4096,16384]. These are public regression items used before in #257.

## Second read at the encoder

[#312](https://github.com/Smallfu666/compress-loop/issues/312) uses `--prefix-reread` on both rate commands. With the original cache as the past, feed positions 1 through n−1 again at positions n through 2n−2. Each second-pass row can attend to the entire original prefix. Keep the first row exactly. Average the remaining original values with the second-pass values in `reread_v`. In `reread_kv`, also rotate the repeated keys back by n−1 positions and average them with the original keys.

The folded cache enters the #301 codec with the original queries. The #309 copy probes still compare against the original model cache. The same decoder applies to both variants. Compare against band_repack and copy_both on all 13 original development pairs. This adapts the motivation of [Re-Reading](https://arxiv.org/abs/2309.06275) and [prompt repetition](https://arxiv.org/abs/2512.14982) to the prefix alone. The actual question and generation remain unchanged.

## Shrinking the joint correction

[#314](https://github.com/Smallfu666/compress-loop/issues/314) uses `--recall-shrinkage` on both rate commands. Keep the original #309 acceptance decision. If accepted, try 25%, 50% and 100% of the quantized offsets and round again to the same grid. Require at least half the original reduction on each of the two copy losses.

`copy_min` uses the smallest qualifying scale. `copy_kl` minimizes forward KL from the original model on the last 64 prefix tokens among qualifying scales, breaking ties toward smaller corrections. These tokens participate in selection. The wire format and decoder are unchanged. To confirm a selected variant, pass the same `--arm` to both the confirmation and replay commands.

## Repeating correction fits

[#316](https://github.com/Smallfu666/compress-loop/issues/316) tests whether independent fits agree before measuring a change in scale. The [previous control](https://github.com/Smallfu666/compress-loop/issues/314#issuecomment-8000182516) changed one score at identical packet size. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python. Use `--stable-recall` with both rate commands. Each fit requests deterministic PyTorch algorithms for its six gradient steps, then restores the prior settings before selection and generation.

`stable_full`, `stable_min` and `stable_kl` use the full, smallest qualifying and minimum tail KL policies respectively. Compare the SHA-256 of the full packed correction across all three fits on each prefix. The sent correction hash covers the final rounded offsets only when accepted. Neither hash is needed by the decoder. Use `--arm` for confirmation and replay. Agreement on this hardware does not imply reproducibility across platforms.

## Wider prefix sampling

[#318](https://github.com/Smallfu666/compress-loop/issues/318) uses `--span-coverage` for encoding and replay with the same deterministic fitting setup. Take three distinct eight-token spans in each of the 16 bins, aligned to the start, middle and end. If a bin would have fewer than 24 tokens, keep only the original start view throughout. Each view runs separately against the same cache.

`span_pool` fits the original six steps on start spans. `span_cycle` cycles through start, middle and end twice. Both send the full rounded correction only if the mean loss across views decreases separately for the even and odd bins. This increases encoder work without adding decoder state. Compare with `stable_full` and `band_repack`.

## Selecting a rounded step

[#320](https://github.com/Smallfu666/compress-loop/issues/320) uses `--recall-path` for encoding and replay. Keep the deterministic `stable_full` trajectory on the original start spans. At each of six steps, round the offsets and measure both copy losses. For `step_balanced`, discard steps failing to reduce either loss strictly. Minimize the larger of the two fractions of original loss remaining, breaking ties toward earlier steps. A zero initial loss on either split precludes strict improvement. If no step qualifies, send only the base reconstruction. The packet contains at most one correction.

## Spending unused bytes on projected residuals

[#322](https://github.com/Smallfu666/compress-loop/issues/322) uses `--residual-refill` for encoding and replay. The main streams are repacked after the original marginal allocation is set. In `refill_step`, extend the stable ranking of positive gains with extra 24-byte groups. Binary search the group limit using serialized bytes including the side mask, table and a full four-bit joint correction. Keep the original allocation if no expansion fits.

Run the #320 checkpoint selection on the expanded reconstruction. The diagnostic checks the serialized main stream and the old groups inside the expanded mask. The added groups can change the decoded tail before fitting. The correction itself still preserves its input tail. No additional decoder fields are required.

## Haar root and detail precision

[#324](https://github.com/Smallfu666/compress-loop/issues/324) uses `--haar-precision` for encoding and replay. Compare `step_balanced` with two new fixed profiles. After the forward Haar transform, multiply both K and V root rows by √2 for `root_step` or 1/√2 for `detail_step`. The entropy coder chooses a global step for each stream as before. Changing the relative magnitude changes which coefficients are rounded away.

The decoder derives roots from the existing order and group sizes. Divide received root keys and V innovations by the same factor before inverse Haar synthesis. This works because the per-row linear key predictor commutes with a common scale. Use the same profile on both sides. The original `band_repack` supplies an extra diagnostic packet to check layout and replay. Only the three calibrated profiles enter the paired screen.

## Position-dependent residual gains

[#326](https://github.com/Smallfu666/compress-loop/issues/326) uses `--radial-residual` on both rate commands. After an accepted #320 correction, project each residual x−y onto the reconstructed head vector y. Clip the coefficient to ±0.25 and approximate the position-by-head matrix with its top four singular directions. Send int8 position factors and FP16 scaled directions for keys in `radial_k` or values in `radial_v`.

Reconstruct the actual gains, clip and apply them to the interior in BF16. Only send the factors if the full packet fits, squared reconstruction error falls for the affected stream, and both copy losses remain below the uncorrected base. Otherwise send the original #320 packet. Use the same profile for replay. The decoder uses no model or prefix probes.

## Local information weighting

[#328](https://github.com/Smallfu666/compress-loop/issues/328) uses `--local-information` on both rate commands. `rare_step` scores each stored label by the negative log of its frequency. `transition_step` instead uses the negative log of its conditional frequency after the previous label. Its first score is zero. Both use only the transmitted low 16 bits, so colliding labels share counts.

Average the scores over the current position and up to four neighbors on each side. Round the mean to ten decimal places to group numerical ties. Select up to one eighth of positions, excluding ties with the first position outside that budget. Double their lag residuals before the weighted Haar transform from #251. Recompute the same weights during decoding and undo them after the inverse transform. This needs no priority bitmap. Both profiles use the #320 checkpoint policy.

## Second prefix view

[#330](https://github.com/Smallfu666/compress-loop/issues/330) uses `--second-view` on both rate commands. After #320 selects a rounded correction, `refine_mid` takes the middle eight tokens of each bin and `refine_end` takes the last eight. Skip refinement if any bin has fewer than 24 tokens. Take one signed step of 0.02 on the even bins, then measure both even and odd bins after quantization. Keep the step only when both losses decrease and each original split retains at least half its improvement. Only one correction is sent, with the same packet size and decoder as #320.

Require a changed correction, packet ratio above 600× and P above 95 on the 13 development pairs before checking the unchanged profile on 39 separate public pairs.

## RoPE pair gains

[#332](https://github.com/Smallfu666/compress-loop/issues/332) uses `--rotary-gain` with both rate commands. Independent scaling of the two coordinates in a key pair generally depends on absolute rotation. Instead, interpret the two offsets as a complex gain and map (x, y) to ((1+a)x − by, bx + (1+a)y). This commutes with every rotation in the pair. Qwen3 pairs channel i with i+64. Use all 64 pairs for `rotary_all` or the fastest 32 for `rotary_fast`. Keep independent gains for slower pairs in the latter and for all values.

Use the same map during gradient fitting, rounded checkpoint selection and standalone replay. The #320 four-bit format and two copy losses stay fixed. Both endpoints must select the same profile. [CommVQ](https://arxiv.org/abs/2506.18879) and [PolarQuant](https://arxiv.org/abs/2502.00527) motivate the choice of coordinates.

## Competing continuations

[#334](https://github.com/Smallfu666/compress-loop/issues/334) uses `--span-margin` on both rate commands. For each split and each of the last four token offsets, take the eight observed tokens from the prefix spans. Exclude every occurrence of the target token from its rivals. The margin is the log probability of the target minus that of the most probable rival, or zero if no rival remains. Compute it separately on the original and reconstructed caches.

`span_margin` averages squared positive margin shortfalls over positions with positive original margins. The loss is zero when none qualify. `margin_copy` adds the original #320 loss with unit weight. Use the same objective for fitting and checking all six rounded steps. Calibration uses only the prefix, with separate rivals for even and odd bins. Packet format and decoding are unchanged.

## Prefix-specific residual subspace

[#336](https://github.com/Smallfu666/compress-loop/issues/336) uses `--prefix-subspace` on both rate commands. Before #320, form a matrix of original minus decoded keys after RoPE (`prefix_svd_k`) or values (`prefix_svd_v`). Each interior position has 36,864 coordinates. Exclude position zero and the last 64 positions. Use a seeded randomized SVD with eight oversampling columns and two power iterations. Limit rank to eight and reduce it until the serialized packet fits with room for a full channel correction.

Each right singular vector costs 5,184 bytes for one sign per coordinate and one FP16 mean absolute magnitude per head. Fit the position coefficients to these decoded directions with ridge penalty 0.0001, then quantize to int8 with one FP32 scale per direction. Keep the factors only if they reduce squared error after BF16 rounding. Run the original six-step calibration on that reconstruction. The decoder adds the transmitted factors before applying any channel correction.

## Causal surprisal allocation

[#338](https://github.com/Smallfu666/compress-loop/issues/338) uses `--surprise-allocation` on both rate commands. In a separate encoder pass, predict each prefix token after the first from its preceding context. Rank positions by negative log probability (`surprise_point`) or its mean over the position and up to two neighbors on each side (`surprise_span`). Double the scale in the weighted Haar transform for at most the top sixteenth. Exclude ties at the cutoff. Use #320 for channel fitting.

All permutation entries lie in [0,32766]. If position i is protected, store the bitwise complement of the signed 16-bit permutation entry at slot i. The sign at that slot describes position i, independent of the permutation value. Recover both the flags and original order before building the inverse transform. The decoder uses no model or token likelihoods.

## Main precision from distant prefix attention

[#340](https://github.com/Smallfu666/compress-loop/issues/340) uses `--far-allocation` on both rate commands. For the last 64 prefix queries, normalize attention over all causal keys. Sum squared probabilities on keys at least 256 positions earlier, excluding position zero. Average across queries and the four query heads for each KV head. Divide by the mean across 288 heads and mix equally with one. Use uniform weights when no distant attention is available.

For each latent coordinate take the square root of the mean head weight, weighted by squared synthesis coefficients including channel scales. Clip to [0.75, 1.5]. Multiply the existing K weights in `far_k`. In `far_v` keep K coding unchanged and scale V innovations before quantization. Append the 1024 FP16 factors to the K weight vector, deduct 2048 bytes from the V budget and divide decoded innovations by those factors. Both profiles use #320 channel selection. Compare with `step_balanced` on all development pairs and use `band_repack` for diagnostics.

## Sparse distant key repairs

[#342](https://github.com/Smallfu666/compress-loop/issues/342) uses `--distant-kl` for encoding and replay. Preserve #320 including its rounded channel decision. Consider non-first keys at least 256 positions before the earliest of the final 64 prefix queries. For each key, encode its residual with 128 signs and one FP16 mean absolute magnitude. Score the BF16-rounded change on the first 48 of those queries with causal masking, including the sink and nearby keys in the denominator.

For a single logit shift d, original probability p and decoded probability r, the reduction in attention KL is p d − log(1 − r + r exp(d)). Sum over the probes and four grouped query heads. Rank positive gains globally and transmit the largest that fit the measured packet, including four bytes per index and serialization overhead. Simultaneous changes interact through softmax, so the sum of isolated gains does not measure the joint improvement. Compare `distant_kl` with `step_balanced` and retain `band_repack` for diagnostics only.

## Sharing a value correction across repeated positions

[#345](https://github.com/Smallfu666/compress-loop/issues/345) uses `--shared-v` for encoding and replay. Preserve the #320 packet, including its keys. Within positions 1 through n−320, group repeated low-16-bit labels already present in the packet. Collisions share the same group. For each layer, KV head and group, average the V residuals and propose 128 signs with an FP16 mean absolute scale. Apply the same correction to every occurrence in the group.

Measure each row's decrease in squared V error after BF16 rounding. Weight by decoded causal attention mass across the first 48 of the last 64 prefix queries and the four query heads. Include all causal competitors in the denominator. Require the weighted and unweighted group totals to be positive. Rank by the weighted total across groups and heads. This reduces an upper bound on attention output error from V at fixed probabilities. It does not measure the change in answer quality. Count 22 bytes per group plus serialization overhead. Compare `shared_v` with `step_balanced`, using `band_repack` only for diagnostics.

## Refining nonzero key coefficients

[#347](https://github.com/Smallfu666/compress-loop/issues/347) uses `--key-plane` on both rate commands. Keep the #320 coarse K stream. Spend only the bytes saved by banding K, less 1024 bytes for headers. A 256-byte bitmap selects columns in the weighted Haar domain. For each selected nonzero in row-major order, one bit moves its reconstruction up or down by one quarter of the coarse step. Zero stays zero.

For a nonzero coefficient with residual e and step d, the squared error drops by |e|d/2 − d²/16. Rank columns by their mean drop per nonzero times the squared distant K factor from #340. Send the longest positive prefix that fits. The decoder needs only the bitmap, bits and coarse packet. Compute V innovations, side corrections and #320 channel calibration using the refined keys. Compare `key_plane` with `step_balanced` on all 13 development pairs and keep `band_repack` for diagnostics.

## A shared query direction for distant key repairs

[#349](https://github.com/Smallfu666/compress-loop/issues/349) uses `--axis-k` for encoding and replay. Preserve the #320 packet. For each KV head sum the first 48 of the final 64 prefix queries across its four query heads, weighting each query by its original causal attention mass on positions 1 through n−320. Scale the largest absolute coordinate to seven steps and send 128 four-bit coordinates. Project each distant post-RoPE key residual onto that decoded direction. A zero direction yields a zero update.

Use the signed FP16 projection coefficient and BF16 writeback to score each single-key attention KL reduction as in #342. Rank positive reductions globally. Count 18,432 bytes for the directions, six bytes per row including the index, and serialization overhead. Keep the unmodified packet if no update fits. Compare `axis_k` with `step_balanced`, with `band_repack` for diagnostics. Individual gains can interact through softmax.

## Aligned differences along repeated spans

[#351](https://github.com/Smallfu666/compress-loop/issues/351) uses `--aligned-details` on both rate commands. Take the first lexical Haar pairs and sort the two endpoints of each into chronological order. Chain (i, j) to (i+1, j+1). Rotate the corresponding detail rows once in `aligned_pair` or recursively with population weights in `aligned_tree`. Multiply each off-diagonal rotation coefficient by the product of the two orientation signs. This aligns earlier-minus-later differences even when the lexical order reverses.

Apply the same rotations to K and V after lag prediction and lexical Haar, before K quantization and V prediction from received K. The decoder derives the chains from the packet permutation and sizes, then reverses the extra rotations before the lexical transform. Isolated pairs and lexical roots stay unchanged. Compare against #320 at the same byte limit with no new side information.

## Distant key projections

[#353](https://github.com/Smallfu666/compress-loop/issues/353) uses `--support-k` for rates and replay, and `--arm support_k` for confirmation. Compare with #351 `aligned_pair`. For each KV head choose the query with the largest distant top-two probability gap over the first 48 of the final 64 prefix positions and four grouped query heads. Normalize over every causal position. Exclude position zero and the final 319 positions from repairs.

Send a four-bit direction per channel and the top two original distant inner products along that decoded direction (two int32 indices and two FP32 scores). Project those two rows onto their target planes and clip other projections at the original runner-up. Keep the inner packet when the full serialized extension exceeds the budget. BF16 rounding can change the resulting rank.

On the final 16 prefix queries per query head count unique distant causal winners, coverage by the stored pairs and retained winners before and after projection. Sum positive losses of the original winner's margin over its strongest competitor. These diagnostics do not select a packet.

## Predicting key residuals from decoded values

[#355](https://github.com/Smallfu666/compress-loop/issues/355) uses `--value-key` for rates and replay and `--arm value_key` for confirmation. Keep #351's `aligned_pair` packet, including its channel calibration decision. Center decoded V over positions 1 through n−65 per head and undo RoPE on the remaining K error. Whiten the cross moment by Cholesky with a ridge of 1% of the mean feature variance, floored at 1e−6. Starting at the largest column by norm, take 12 power steps on the right Gram matrix to estimate one right singular vector. Solve for its regression coefficients.

Each selected head costs 134 bytes before serialization for a head index and two signed four-bit vectors with FP16 scales. Rank by positive squared error reduction after decoding both vectors, applying RoPE and rounding to BF16. Fit the longest ranked prefix within 244 serialized bytes per position. Absolute position zero, the last 64 keys and all values stay unchanged. The final 16 prefix queries measure unique distant winner retention independently of head selection.

## Wider zero interval for V innovations

[#357](https://github.com/Smallfu666/compress-loop/issues/357) uses `--deadzone-v` for rates and replay and `--arm deadzone_v` for confirmation. Compare with #351 at the same V reserve of 50 bytes per non-first row. During step search, packing and band repacking, zero each V innovation with magnitude strictly below 0.75 times the step. Round the rest normally. The received K stream, reconstruction grid rule and decoder format stay the same. Recompute side residuals and channel calibration from the resulting cache.

`v_suppressed` counts coefficients that ordinary rounding would keep at the candidate's own step. Compare the two arms' actual steps, nonzero counts, transmitted bytes, innovation error and paired generation scores separately.

## Pairing by common history

[#359](https://github.com/Smallfu666/compress-loop/issues/359) uses `--suffix-pair` for rates and replay and `--arm suffix_pair` for confirmation. Compare against #351. Keep its lag predictor, one aligned rotation, quantizers and channel calibration. Within each full token ID, start with the same lexical order by current token and up to seven predecessors. If four occurrences have histories A, B, B, C, ordinary adjacent pairing splits the two B occurrences.

Start at the longest shared histories. Merge equal-size blocks in order, carrying leftover blocks to the next shorter history, largest first. Emit the remaining blocks in descending size order at each token root. A group with m occurrences contributes exactly floor(m/s) complete aligned blocks of each power-of-two size s. Its blocks smaller than s contain m modulo s occurrences, and larger blocks are never split during later merges.

Transmit the resulting permutation in the existing slots. The #351 decoder needs no history tree. The diagnostic checks its output against the new decoder on the same packet. Report how many positions gain or lose shared history with their first partner, counting changes in unpaired status separately. A higher total shared length does not guarantee better generation.

## Allocating key precision from prefix copy gradients

[#361](https://github.com/Smallfu666/compress-loop/issues/361) uses `--copy-gradient` for rates and replay and `--arm copy_gradient` for confirmation. Feed the eight even-bin excerpts from #351 to the model after the original prefix cache minus its last 64 rows. Differentiate the mean log probability of tokens five through eight within each excerpt with respect to the cached values. The odd bins still participate in #351 channel selection. Compare their copy loss before calibration to measure transfer of the new allocation.

For each KV head, sum squared gradients over non-first rows (T) and over the 32 original continuation rows (S). Score the head by max(0, S − 32T/(n−65)) / (T + 0.01 mean(T) + 1e−12), setting scores to zero for T ≤ 1e−12. Blend 25% mean-normalized score with 75% uniform influence. Project onto K with #340's squared synthesis loadings, multiply the existing FP16 weights and recompute V innovations, side corrections and channel calibration. No signal or fewer than 193 positions leaves #351 unchanged. Its decoder reads the packet without needing any gradients or head weights.
