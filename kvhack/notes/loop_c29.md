# c29. Temporal context on the kept-row list

## Decision before measurement

Only a person submits the best eligible arm. Require identical decoded K, V and mask bytes, generated text and scores to plain v10 (663) on every MRCR dev and RULER dev2 16k, 8k and 4k item. Verify the 726 control against 663. Pool original bytes and serialized archive bytes separately over all four sets. The unrounded ratio must strictly exceed `70.80 * 1.002 / (68.43 / 68.13)` (about 70.630589). This uses 726's local-to-board factor and a 0.2% margin over rank 7. Require a serialized assets.pt of at most 100 MiB and a maximum same-item compression plus decompression time of at most 15 seconds on RULER 16k on H200. An incomplete comparison gives no decision. Choose the highest qualifying ratio, breaking exact ties by fewer passes.

## Method and expected gain

Keep 663's signed coefficients and reconstruction grid. Within each layer, head and kind, visit retained positions in token order, including the forced tail, and restart the numbering for each head. In two passes, code the even rows with the existing context, then condition each interior odd row on the decoded coefficients immediately to its left and right. In three passes, start with multiples of four, use neighbours two rows away for indices equal to two modulo four, then use immediate neighbours for odd rows. Keep the original context whenever the right neighbour is missing. Both neighbours use their own decoding steps, including across the body/tail boundary. All rows within one pass can be retrieved together. Same-token dependencies keep the existing layer, kind and head order.

The c23 previous-row probe saved 10% of K and 4% of V coefficient bits with a lossy predictor. Weighting by c23's 253.1 M K bits and 464.1 M V bits gives 6.1%. At half or three quarters of the rows this suggests roughly 3.1% or 4.6% of coefficient bits if both neighbours together recover the previous-row effect. The existing same-token context can already explain part of that signal, and headers, masks and sinks stay in the archive. I expect 1–3% fewer archive bytes than the chosen one-pass arm. The rank target requires about 3.54% fewer bytes than the 68.13 local control. An optimistic ceiling assuming uniform cost per row and perfect predictions on all refinement rows is 50% or 75% of coefficient bits, before unchanged streams and finite table costs.

Fit two fp16 scalars per coefficient and neighbour distance on six WikiText calibration windows with the base predictor frozen. Compare a constrained blend of the decoded neighbour mean and same-token prediction against an unconstrained two-slope ridge fit. Retain the existing prediction and scale buckets and the same archive-table policy. Select one fit for both pass counts by the smallest total serialized bytes across both temporal arms and both base predictors (independent and previous-layer, eight prediction buckets) on independent synthetic 4k, 8k and 16k samples. A tie goes to the constrained blend. Use the real H200 run for the final choice.

## CPU grid

Six synthetic 1,024-token windows supply the fit. Each head has a signal interpolated between random knots every 16 tokens. Each layer adds same-token shared signal and independent noise. Random per-head scores produce gaps between retained tokens. A separate seed at each measurement length supplies a held-out cache. Every entry below is the size in bytes of the complete pack2 archive after `torch.save`. All 30 decoded caches matched plain v10 byte for byte.

| Same-token sources | Temporal fit | Passes | 4k | 8k | 16k | Pooled bytes |
|---|---|---:|---:|---:|---:|---:|
| Independent | None | 1 | 15,081 | 26,921 | 50,985 | 92,987 |
| Independent | Blend | 2 | 14,697 | 26,153 | 49,257 | 90,107 |
| Independent | Blend | 3 | 14,633 | 25,833 | 48,809 | 89,275 |
| Independent | Linear | 2 | 14,761 | 26,089 | 49,257 | 90,107 |
| Independent | Linear | 3 | 14,633 | 25,897 | 48,681 | 89,211 |
| Previous layer | None | 1 | 15,081 | 26,793 | 50,601 | 92,475 |
| Previous layer | Blend | 2 | 14,633 | 26,025 | 49,001 | 89,659 |
| Previous layer | Blend | 3 | 14,569 | 25,769 | 48,617 | 88,955 |
| Previous layer | Linear | 2 | 14,633 | 25,961 | 48,937 | 89,531 |
| Previous layer | Linear | 3 | 14,569 | 25,705 | 48,425 | 88,699 |

The unconstrained fit takes 357,548 bytes across the four temporal arms, versus 357,996 for the blend. Both H200 pass counts use the unconstrained fit. Two passes saved 3.10% and 3.18% against their respective independent and previous-layer synthetic controls. Three passes saved 4.06% and 4.08%. The synthetic inputs have deliberately smooth temporal structure. WikiText gains, benchmark ratios and H200 latency still need measurement.

The v10, packer, DPCM probe and entropy coder suites passed all 165 CPU tests. The two- and three-pass packed archives decoded in separate processes with both layer configurations. Golden pack2 digests matched the original 726 and c28 archives. Reproduce the grid with `python -m pytest -p no:cacheprovider -s kvhack/tests/test_v10_ctx3.py -k synthetic_grid`.

## Fitting and archive format

The fit predicts the original live KLT coefficient using the mean of its two plain reconstructions and the frozen same-token prediction. A missing same-token source contributes zero. Each fit uses the actual target parity and the two endpoints from the same window and head. Both features and the target are expressed in units of the target row's step. The ridge penalty is 0.001 times the mean diagonal of that coefficient's two-feature Gram matrix. The blend constrains the two slopes to sum to one and lie in [0, 1]. The linear fit leaves both slopes free. The codec computes bucket locations in float64 and preserves c28's scale sub-bucket when enabled.

The encoder visits heads in the decoder's order and queues unchanged symbols in pass, row and column order within each head and kind. The decoder retrieves one batch per nonempty pass, writes coefficients back at their original row indices, and then exposes the complete head to later same-token predictors. A two-pass Qwen3-8B asset carries 294,912 temporal weight bytes, and three passes carry 589,824, before serialization. One-pass packing drops the temporal weights and omits the pass tag, preserving the 726 and c28 archive formats.

## H200 comparison

Run `bash kvhack/tools/loop_c29.sh` from the repository root in an existing H200 allocation with the model, WikiText and dev sets cached. Set `KVH_STORE` and `KVH_DATA` as for c28. Supply the original 726 independent fit via `KVH_PRED_WEIGHTS` or the cached c25/c24 bundle. With no available control weights the driver fits VK independent on the same six WikiText windows.

Set `KVH_C28_WEIGHTS` to the winning c28 predictor bundle, `KVH_C28_LAYERS` to `previous` or `independent`, and `KVH_C28_BUCKETS` and `KVH_C28_SCALE_BUCKETS` to its bucket counts. With a c28 bundle the defaults are previous, 8 and 1. For example, the c28 previous-layer 16-bucket arm uses `KVH_C28_WEIGHTS=out/c28_weights.pt KVH_C28_BUCKETS=16 bash kvhack/tools/loop_c29.sh`. Without a c28 bundle, 726 also supplies the one-pass reference for the two temporal arms.

The driver times plain 663, 726, the supplied c28 arm, and the two temporal variants through sbench. A separate untimed pass checks each decoded cache against plain on the same prefill. The gate joins these checks with generated outputs and timings by shard, item ID, hash and protocol. It prints serialized asset sizes, pooled ratios, maximum 16k compression and decompression times, and the largest paired sum. The real asset sizes and submission decision are pending.
