# c27. Context-conditioned rANS for plain v10 symbols

## Decision before the run

Compare plain k16v15, int+pack2, ctx+pack2 with transmitted tables, and ctx+pack2 with fixed tables on `mrcr r16 r8 r4`. Check each item's prediction text and scores against plain, including MRCR difflib. Require complete matching item IDs, hashes, protocols and original sizes. Pool the ratio as total original bytes divided by total serialized archive bytes.

Only a person submits. A ctx arm qualifies only if every item matches plain, its unrounded pooled ratio strictly exceeds 64.589, and its largest per-item sum of compression and decompression time on RULER 16k is at most 15 seconds on H200. The ratio threshold targets rank 7 with margin. A ratio strictly above 66.0 also clears rank 6. Among qualifying ctx policies choose the smaller pooled archive. An incomplete comparison gives no submission decision.

## Expected saving

The c23 plain coefficient baseline was 253.1 M K bits and 464.1 M V bits. The c24 lossy predictor saved about 12% of coefficient bits and 7% of archive bytes, but changed decoded values. The c25 integer predictor saved about 1.6%. I expect conditioning on half-step predictions to recover part of that gap, between 1.6% and 12% of coefficient bits versus plain. This is a forecast. Coarse buckets, table mismatch, literals, rANS states and queue lengths can reduce or erase the archive saving. Compare each ctx policy with int+pack2 to isolate the gain beyond c26 packing.

## Codec and calibration

Both policies code the signed symbol from plain v10. Within each layer the predictor visits V heads in ascending order, then K heads. It gathers c25's same-slot decoded KLT coefficients, source-presence flags and bias. The matrix product and division by the decoder's row step use float64. For a prediction in step units `u`, the bucket center index is `clamp(round(2*u), -3, 3)`, with ties rounded to even. Each of the seven half-step buckets shares a table across layers and heads within its v10 kind and spread group. An eighth bucket covers targets with no fitted column or no available source slot, including the first V head. A present source that predicts zero has its own bucket.

There are 400 tables, each with 4,096 probability slots. Symbols from −31 through 31 have direct entries. The remaining entry represents a signed 16-bit literal. The encoder stably groups symbols by table and codes the resulting queues in one interleaved rANS stream. It sends one length per queue. The decoder expands the queues with a slot lookup, then computes contexts one head at a time. Within a head it consumes the next symbols from the indicated queues in row and column order. Plain v10 reconstruction supplies the coefficients for the next head. No per-coefficient table IDs travel in the archive.

With `KVH_CTX_TABLES=archive`, normalized frequencies travel with the archive. Pack2 tries c26's compact table coding on the frequencies and queue lengths together. With `KVH_CTX_TABLES=fixed`, `fit_pred.py --ctx-from` reuses the original predictor and fits frequencies on the six 4k WikiText calibration windows at k16v15. Every entry has at least one slot. An unseen bucket uses its pooled v10 group. An entirely unseen group favors zero. The packed `assets.pt` stores 51,200 frequency bytes alongside the predictor. Only queue lengths are candidates for compact table coding in this arm.

## Run and measurements

Run `bash kvhack/tools/loop_c27.sh` from the repository root in an existing H200 allocation with the cached model, WikiText and dev sets. Set `KVH_PRED_WEIGHTS` to the c25 VK independent weight bundle. The script makes a separate fitted file and bakes both policies at keep 0.20, K 1.6, V 1.5 and a 128-token half-step tail.

Before sbench, the byte probe reuses one prefill per item across all arms. It compares the compact archives' decoded K, V and mask bytes with plain on four RULER dev2 items and two MRCR dev items. `out/c27_bytes.jsonl` records each stream component, queue lengths, table bytes, side tensors, serialization overhead and the three pack2 layout sizes. Each arm uses its own smallest pooled layout. The gate log reports pooled ratios, item differences, and maximum compression, decompression and paired time on RULER 16k. Probe time and offline fitting time are outside those measurements.

The CPU regression fixture uses six synthetic 1,024-token training samples and a separate 8,192-token sample. V predicts the sign of K while the magnitude of K can lie on either side of its first quantization threshold. With pack2, int used 26,345 serialized bytes. Both ctx policies used 22,697 bytes and reproduced the plain K, V and mask bytes. The WikiText fit, real-item archive sizes and H200 timings await the GPU run.

<!-- benchmark begin -->

Pending the four-arm H200 benchmark.

<!-- benchmark end -->
