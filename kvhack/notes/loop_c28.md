# c28. More context for the 663 symbols

## Decision before measurement

Criteria: Only a person submits the eligible new arm with the highest pooled ratio. Compare every item with plain k16v15 (663) and the independent, eight-bucket archive-table pack2 control (726). Require identical decoded K, V and keep-mask bytes, generated text and scores. A difference between the two controls invalidates the comparison. Use MRCR dev and the same RULER dev2 16k, 8k and 4k items as c27. Pool original and serialized bytes across all four sets before dividing.

The unrounded ratio must strictly exceed `70.80 * 1.002 / (68.43 / 68.13)`, approximately 70.630589. This requires 3.54% fewer pooled archive bytes than c27's 68.13 control at the same original size. The largest same-item sum of compression and decompression on RULER 16k must be at most 15 seconds on H200. The actual serialized assets.pt must fit 100 MiB. Reserve 1 MiB when packing new arms. Incomplete runs give no decision. Break an exact size tie in favor of fewer buckets.

## Experiment

Fit VK previous-layer weights on the six WikiText training windows. The previous layer supplies the same kind and head at the same token position, with a presence bit for missing slots. Use v10's plain decoded coefficients as runtime inputs and compute predictions in float64. Predictions select entropy tables. Both endpoints still reconstruct every signed symbol on 663's original grid.

Compare the previous-layer arm at eight buckets with finer signed-prediction buckets and a split on local residual scale. Fit one intercept and slope per target column on the six WikiText windows. Regress the absolute prediction error on the row's mean absolute source feature, including the source-presence flags. Use only rows with a present source. A missing predictor stays in bucket zero. Express the predicted absolute error in units of the decoding step. Two scale buckets split at 0.5, and four split at 0.25, 0.5 and 1.

The synthetic grid uses (prediction buckets, scale buckets) of (8,1), (16,1), (32,1), (8,2), (16,2) and (16,4). Eight prediction buckets retain 726's seven signed half-step centers and missing bucket. The finer grids use quarter-step centers. Select the richer configuration with the smallest sum of serialized bytes on independent 4k, 8k and 16k synthetic samples, breaking ties by fewer total buckets. Charge queue lengths, tables, compact pack2 coding and serialization. Compare that configuration with the eight-bucket previous-layer arm on H200. Each archive supplies its own frequency tables.

At 16,384 tokens the current head-major decoder would turn 576 batched head/kind visits into about 1.89 million sequential row visits for temporal feedback. That gives the entire codec less than 8 microseconds per visit. Earlier heads, V before K, previous layers and the shared entropy-queue cursors also constrain batching. The proposer has no H200 timing for a vectorized temporal decoder, so this round skips the temporal arm under its implementation condition.

To cost the existing row-at-a-time operation locally, time only `ContextQueues.take` on 4,096 synthetic rows with 64 live columns and 400 queues. Use one CPU thread, precomputed table IDs, one warm-up and the median of five passes. This measures queue consumption before feature gathering, prediction or reconstruction.

## CPU results

The fixture uses two layers, three heads, eight coefficients and eight forced tail positions at keep 0.20. K and V share a latent signal across layers and a row-dependent amplitude. Synthetic scores select overlapping, nonidentical sets of rows. Train on six synthetic 1,024-token windows and measure on a separate seed at each length. Values below are bytes from complete `torch.save` archives on arm64 CPU with PyTorch 2.15.0 and Python 3.12.11. Every configuration reproduced plain v10's decoded K, V and masks on all three samples.

| Predictor | Prediction × scale buckets | 4k | 8k | 16k | Total bytes |
|---|---:|---:|---:|---:|---:|
| 726 independent | 8 × 1 | 12,905 | 22,825 | 41,897 | 77,627 |
| Previous layer | 8 × 1 | 12,457 | 21,929 | 40,105 | **74,491** |
| Previous layer | 16 × 1 | 12,841 | 22,185 | **40,041** | **75,067** |
| Previous layer | 32 × 1 | 13,417 | 22,761 | 40,617 | 76,795 |
| Previous layer | 8 × 2 | 12,905 | 22,249 | 40,361 | 75,515 |
| Previous layer | 16 × 2 | 13,609 | 22,953 | 40,745 | 77,307 |
| Previous layer | 16 × 4 | 14,377 | 23,401 | 40,425 | 78,203 |

The eight-bucket previous-layer arm saved 4.04% of the synthetic control's pooled bytes. Sixteen prediction buckets won the richer grid and saved 64 bytes over eight buckets at 16k. The two shorter archives cost 640 extra bytes together. Both arms advance to the H200 comparison. The scale head remains available through `fit_pred.py --ctx-scale` and `KVH_CTX_SCALE_BUCKETS`.

The 726 regression uses the SHA-256 of a pack2 blob captured before the codec edits, with fixed synthetic weights, scores and coefficients. Separate encoder and decoder processes also reproduced the plain cache with previous-layer weights and with the finer and scale grids.

The v10, packer, entropy coder and DPCM probe suites passed all 156 CPU tests. Synthetic driver logs exercised the strict ratio boundary, paired 15-second timing, asset cap, GPU type, cache and output differences, control disagreement and incomplete shards.

For the temporal diagnostic, the median queue read took 17.77 microseconds per row on the local CPU. At 1,886,976 visits this projects to 33.54 seconds of CPU queue reads alone. The H200 allowance for all work is 7.95 microseconds per visit in that traversal. H200 temporal latency is unmeasured.

## Assets and H200 run

The c24 difference of 84.6 MB versus 68.1 MB of fp16 weights adds about 15.74 MiB to the 79.8 MiB 726 asset. That projects to about 95.5 MiB before differences in serialization overhead. The packer measures the complete file. Above 99 MiB it tries DEFLATE on the fp16 weight bytes, restores their original shapes on load, and rejects a file still above 99 MiB. This storage fallback changes zero weight bits and costs zero prediction quality. The forced-fallback CPU test compared the weights and the serialized codec archive byte for byte.

Run `bash kvhack/tools/loop_c28.sh` from the repository root inside an existing H200 allocation, with cached model, WikiText and dev data plus `KVH_STORE` and `KVH_DATA`. For the original 726 control, set `KVH_PRED_WEIGHTS` to the c25 VK independent bundle. The driver also looks for the c24/c25 local bundles. With no bundle it refits both layer variants in one collection of the six WikiText windows. Both c28 arms use the same fp16 weights from `fit_pred.py --layers previous` or the previous-layer variant of the combined fit.

The driver times the four packed arms through sbench. A separate pass compares every candidate's K, V and masks with plain on the same prefill, outside those timings. The gate joins the cache checks, identity baselines and sbench outputs by shard, item ID, hash and protocol. It prints actual asset sizes, per-arm pooled ratios, maximum 16k compression, decompression and paired times, then the best qualifying arm. The real fitted asset size, pooled ratios and H200 timings await this run.
