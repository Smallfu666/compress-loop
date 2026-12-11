# c21. Can reconstruction keep fewer KV slots?

## Decision before the GPU run

Criteria: Advance a keep-0.15 KVzip or KVzip+ arm to RULER dev3, held-out RULER and MRCR test only if all three conditions hold on the matched screen:

- RULER dev2 P is at least KVzap keep-0.20 P minus 1.0 point.
- MRCR-48 P is at least KVzap keep-0.20 P minus 2.0 points.
- Every RULER 16k item has H200 `t_compress <= 12.0` seconds, including the first item.

Use the same 78 RULER dev2 items (26 each at 4k, 8k and 16k) and 48 MRCR items (24 dev and 24 validation). P is 100 times the sum of candidate scores divided by the sum of identity scores on matching items. Pool the three lengths for RULER and the two splits for MRCR, using the harness score and sbench's difflib score respectively. Apply the margins before rounding. An incomplete comparison cannot qualify an arm. A screen pass warrants a full gate only.

## Arms and scoring

Run `bash kvhack/tools/loop_c21.sh` from the repo root in an H200 allocation with the existing assets and screen data. Compare KVzap and KVzip at both 0.20 and 0.15, plus KVzip+ at 0.15. Every arm uses head_all and K 1.6 / V 1.5. The KVzap 0.15 arm measures the effect of the smaller budget alone. Moving from 0.20 to 0.15 removes a quarter of the budgeted rows. If all bytes scaled with that count, 62.4x would become 83.2x. Sinks, metadata and changes in symbol entropy affect the actual ratio.

KVzap keeps its prefill regression output. KVzip reuses v5's teacher-forced repeat prompt and up to 2,048 context tokens per replay. Each chunk starts at the original cache boundary, drops the three-token Qwen user prefix from the replay text when present, and sees the entire original cache. The question is supplied after decompression. For each query in the repeat prompt or replayed text, combine the full-cache row log-sum-exp and the causal replay row log-sum-exp. Subtract this log denominator from each scaled context logit and take the maximum over replay queries, chunks and query heads sharing a KV head.

KVzip+ also subtracts the log L2 norm of the replay hidden state passed into self-attention, before taking the query maximum. For each query head separately, add the log norm of the original cached value projected by that head's columns of the output projection. Then maximize over the query heads in its group. The two factors must correspond to the same query head. The value norm comes from the quadratic form with that head's Gram matrix, computed once per item and layer.

Both replay modes rank natural logs on a common scale across all layers and heads. The log is monotone, avoids exponentiating small probabilities, and lets KVzip+ apply its factors on the correct axes. There is no per-head rescaling or blending with KVzap. V10 takes exactly `round(keep * layers * kv_heads * non_sink_tokens)` body slots unless the forced tail alone exceeds that budget. The four sinks per head are stored separately. Selection, tail protection, quantization and rANS are the same for every arm.

## Expected cost at 16k

The v5 log reports 5.4 s for its whole H200 compression, including 2.1 s for the reconstruction forward. As a planning estimate, allow about 5 s for replay and scoring, 2–4 s for v10 selection, coding and saving, and up to another second for KVzip+ norms. That gives roughly 7–9 s for KVzip and 8–10 s for KVzip+ on an idle H200. Only the v5 figure is measured. The 12 s cutoff budgets about 48 s for compression under the prior 4x slowdown assumption and leaves about 12 s of the 5090 item limit for the other stages.

For 36 layers, 8 KV heads, 32 query heads and head dimension 128, the bf16 context cache is 2.25 GiB. A replay cache grown to the end of a chunk is about 2.54 GiB. The largest numerator tile is 1 GiB (32 x 1,024 x 16,384 bf16 logits), and the repeated context keys for the active layer are 128 MiB. Per-query-head maxima for all layers take 72 MiB in fp32. The value-norm calculation runs after replay and avoids a token-by-residual-width projection for every head. These buffers and roughly 15.3 GiB of model weights leave room within 32 GB for activations, masks and kernel workspaces. This is a sizing estimate. Backend choice, allocator overhead and the end-to-end 5090 limit still need hardware verification.

The launcher runs one sbench process at a time to avoid GPU contention. After the sbench table it prints one line per replay arm and RULER 16k item with item ID, actual context length and compression seconds. These lines are also in `out/c21_screen.log`. Raw values are in `out/r16_c21_*.jsonl` under `t_compress`. This harness interval includes serialization and device synchronization. The decision uses its maximum at full precision and checks the hardware reported in the shard log.
