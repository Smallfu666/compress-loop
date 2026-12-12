# c30 · Fine context and side streams

## Decision rule fixed before measurement

Use plain 663 as the decoded-cache and generated-output reference. Run the best previous arm as control and compare the same predictor with side coding, parametric context, and both on MRCR dev and RULER dev2 at 16k, 8k and 4k. Pool original bytes and serialized archive bytes across items before dividing. A candidate qualifies only if every item's K, V, mask, generated text and scores match 663, the unrounded pooled ratio exceeds 70.63, assets.pt is at most 100 MiB, and every 16k item's compression plus decompression takes at most 15 seconds on H200. Recommend the highest qualifying arm for human submission. A ratio above 72.95 also clears the local target for board rank 6 (73.19). The rank 7 target uses 726's local-to-board factor for 70.80. Missing items, timings or identity evidence give no decision.

## CPU selection and method

Use c29's held-out synthetic 4k, 8k and 16k grid and previous-layer predictor. Fit on six separate 1,024-token windows. Compare complete serialized archives against 16-bucket archive tables at each of one, two and three passes. Keep the parametric model only if it saves pooled bytes separately at each pass count and decodes identically to plain. Side coding gets a separate comparison on the same grid and on a synthetic 36-layer cache. Synthetic bytes do not establish a leaderboard ratio or GPU timing.

The parametric arm uses the continuous same-token prediction, refined on interior temporal rows when enabled. Code the original signed coefficient with a location on a 1/16-step grid and a quantized residual scale. Build probability intervals in float64 on CPU and fit compact scale parameters per spread group and kind. A c28 uncertainty head, when available, supplies predicted absolute residuals. The side arm packs the binary representations of head statistics and sink data across layers, and reduces the number of rANS states for short streams. Both arms preserve the original quantization, predictor feedback and reconstruction.

## Codec

The location grid covers −31 to +31 in sixteenths of the target row's decoding step. Interior temporal rows use c29's fitted two-neighbour prediction before rounding to the grid. An absent predictor or unpredicted column starts at zero. Each kind and spread group has one byte for positions with a usable c28 scale prediction and one for the rest, 100 bytes total before compression. Each byte selects a scale and a Gaussian/Laplace mixing weight of 0, ½ or 1. The 32 scales are quarter-octaves from 1/16 step. With a scale head, convert predicted mean absolute residual to a standard deviation using the Gaussian factor, then apply the fitted log-scale offset. Without the head, the fitted index gives the scale directly.

Both processes integrate the same float64 CPU CDF over each signed integer's bin. Both tails outside [−31.5, 31.5] contribute to the escape. Integer frequencies sum to 4096 with at least one slot per literal and escape. Zero is an ordinary literal and escaped values retain their original int16 payloads. An earlier prototype rotated literals at the support boundary. The measurements below use the absolute-symbol CDF, which assigns the outside tail to the escape even when the predicted location is near ±31.

The encoder minimizes sampled code length using those frequencies. It takes up to 4,096 stratified symbols per layer and kind. Only occupied cells get queues. The archive carries their delta-coded IDs, queue lengths and fit bytes. All probability tables are regenerated from the formula. The encoder and decoder visit symbols in the same head and temporal pass order as the control.

Side coding collects the original fp16 bit patterns of means, head scales and sink RMS values into one stream. Sink Lloyd-Max nibbles are folded reversibly around the two central levels and pooled across kinds and layers. Each stream and the final rANS states use equal-significance bit planes with level-1 DEFLATE and a raw fallback. A short context stream uses one lane per 1,024 symbols rounded up, dropping the usual minimum of 32. The plain rANS path also reduces its minimum for short streams. Each archive records how to restore its side streams.

## CPU results

All entries are complete serialized archive bytes. The controls use the c28 previous-layer predictor with 16 location buckets and one scale bucket. The synthetic predictor has no uncertainty head, matching the c28 GPU fit. A separate fresh-process test covers a fitted scale head. The same samples, steps, scores and predictor weights are used within each pass count.

| Passes | Arm | 4k | 8k | 16k | Pooled bytes | Saved vs control |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Control | 15,529 | 27,241 | 50,985 | 93,755 | |
| 1 | Side | 15,465 | 27,113 | 50,921 | 93,499 | 256 |
| 1 | Param | 14,953 | 26,921 | 51,241 | 93,115 | 640 |
| 1 | Both | 14,889 | 26,793 | 51,177 | 92,859 | 896 |
| 2 | Control | 15,081 | 26,217 | 48,937 | 90,235 | |
| 2 | Side | 15,017 | 26,153 | 48,873 | 90,043 | 192 |
| 2 | Param | 14,377 | 25,769 | 48,873 | 89,019 | 1,216 |
| 2 | Both | 14,313 | 25,705 | 48,745 | 88,763 | 1,472 |
| 3 | Control | 14,889 | 25,897 | 48,361 | 89,147 | |
| 3 | Side | 14,825 | 25,833 | 48,233 | 88,891 | 256 |
| 3 | Param | 14,313 | 25,513 | 48,169 | 87,995 | 1,152 |
| 3 | Both | 14,249 | 25,449 | 48,105 | 87,803 | 1,344 |

Param alone passed the pooled rule at all three pass counts, saving 0.68%, 1.35% and 1.29%. At 16k with one pass it cost 256 bytes. With both options the pooled savings were 0.96%, 1.63% and 1.51%. All 36 grid decodes matched plain v10, including every K, V and mask byte.

On a separate seed with 36 layers, eight heads, width 128 and 128 tokens, side coding reduced the complete archive from 731,049 to 713,129 bytes, saving 17,920 bytes (2.45%). Head statistics and sinks together fell from 297,534 to 280,548 bytes. Final states fell from 7,144 to 6,667 bytes. The rest of the saving comes from archive layout. This item uses random bf16 inputs, an identity basis, a four-column synthetic predictor, and an eight-token forced tail. Its side-stream share is much larger than at contest lengths.

Reproduce the measurements with `python -m pytest -p no:cacheprovider -s kvhack/tests/test_v10_ctx4.py`.

The v10, packer, DPCM probe and rANS suites passed all 178 CPU tests. Packed single-option and combined arms matched plain v10 with encoding and decoding in separate processes. Default and explicitly disabled c30 options reproduced the 726, c28 and c29 archive fingerprints.

## H200 comparison

From the repository root, set `KVH_STORE` and `KVH_DATA` to the cached assets and RULER data and run `bash kvhack/tools/loop_c30.sh`. The default control uses `out/c28_weights.pt`, previous-layer inputs, 16 prediction buckets, one scale bucket and one pass. Override the bundle with `KVH_C28_WEIGHTS`. For a winning temporal control, also set `KVH_C29_TEMPORAL` and `KVH_C29_PASSES=2` or `3`. The packer checks that the temporal bundle's base weights, columns and asset identities match c28 before borrowing its temporal head. The four arms use that same control configuration.

The driver evaluates plain 663 alongside the four arms, checks every cache on a shared prefill outside the timed runs, and joins text, scores, bytes and timings by item and protocol. It reports the maximum same-item 16k compression plus decompression time and uses exact fractions for both rank thresholds. An exact ratio tie keeps the earlier arm in control, side, param, combined order. H200 timings, real asset sizes, four-set pooled ratios and the submission decision are pending.

CPU fixtures exercised driver packing with one and three passes. Gate fixtures covered a qualifying arm, a cache mismatch, an over-time item, equality at the rank 6 cutoff, a failed pooled ratio and a missing shard.
