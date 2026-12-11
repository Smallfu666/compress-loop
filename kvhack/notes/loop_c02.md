# c02 · Predicting fine KLT coefficients

## Question and decision rule

At a fixed fine fraction and coarse policy, can prediction reduce the bytes needed for the same restored cache? Expect the largest savings on repeated, similarly selected contexts. The upper bound on saved bytes is the entire fine-body stream. Tail, sinks, mask, statistics and any coarse stream still count, as do the offsets and fitted weights. If the fine-body share of the baseline archive is f, even free fine symbols can improve its ratio by at most 1/(1−f).

Before measuring, require bit-exact integer recovery, identical v11 archives with prediction disabled, and identical restored bf16 values with prediction enabled at the same tier settings. On a repeated-segment CPU fixture, require at least a 2× reduction in the complete serialized archive. This tests the mechanism only. On real items, compare total saved bytes using identical question-agnostic items and assets. Drop the rate hypothesis for a workload if the archive fails to shrink. Record the maximum isolated 16k time against the 60 s item limit. Comparing different fine fractions or coarse policies also requires separate RULER, LongBench and MRCR quality results.

## Predictor and byte format

The quantizer, selection, de-RoPE and KLT are inherited from v11. Prediction covers fine main-body positions in increasing original position within each layer, K/V kind and KV head. A distance of five means five kept positions in that head. Original token gaps can differ. The forced tail uses its own step and stream. Sinks and coarse coefficients keep their existing representations. With `KVH_COARSE=0`, the codec skips coarse coefficients and returns the per-head attention mask in original position order. The full-length K/V tensors preserve absolute cache length.

The implementation follows the predictor described in the round brief with three bounded-cost choices.

- Reset history every 256 kept positions in each unit. Pack all units and their frames into a single batch. A short or sparsely selected head shares that batch with long heads. Only the last frame of a unit can have padding.
- Use the two preceding integer coefficient vectors. Find up to two more vectors within `KVH_WINDOW` kept positions. Rank candidates by the reduction in squared error at unit gain, `2 dot(leftover, ref) − ||ref||²`, on the first 12 active KLT directions. Select a positive improvement, subtract the reference's fitted contribution, then search the leftover again. Both matches exclude the preceding two ranks, and the second excludes the first. Position zero supplies an all-zero vector at a frame boundary or when the search rejects every candidate.
- Estimate each unit's multipliers once per item, on one complete frame near its middle (its valid prefix for a shorter unit). Sequential one-tap fits choose provisional matches. A joint least-squares fit on these references adds a small diagonal ridge for duplicate or zero references. Clip each gain to [−1, 1], round to signed Q6 and share it across the unit's frames. The encoder runs the search again with the stored gains. One sample frame and a 12-direction search can miss correlations elsewhere in the item.

Let q be v11's quantized int16 coefficient. Each prediction term uses `(int32(ref) * gain + 32) >> 6`. The encoder writes the signed int16 representative of `q − sum(terms)`; the decoder adds the terms modulo 2¹⁶. At the start both histories are zero. If earlier reconstructed integers equal q, both sides obtain the same next prediction from their integer histories, gains and offsets. Addition therefore restores q, including a difference outside the int16 range. This identity permits the encoder to read earlier q directly and process eight target ranks at once. The decoder advances one rank at a time across all frames. It performs integer arithmetic and loads transmitted offsets, so it needs neither a floating-point search nor a repeated fit.

The residual uses v11's signed nibble, int16 escape and RLE-deflate format. Up to eight units share each residual stream. The two additional side buffers use level-one raw deflate. For U participating units, D padded active directions, M matches, F frames and frame width B, the uncompressed gain cost is U × D × (2 + M) bytes and the offset cost is F × B × M bytes. Offsets are unsigned kept-rank distances up to 255, with zero for a missing match. The counts include padded coordinates and frame ends. Unit order, frame boundaries, valid positions and directions come from the v11 mask and fixed assets. The measurements below include both side buffers, escapes, every other tier and torch archive overhead.

## Proposed GPU run

Use the same fitted files and question-agnostic item IDs as c01. All three packs use two matches, a 128-kept-token search window, the 128-token protected tail and the c01 K/V steps of 1.0/1.5. Pack from the repository root.

```sh
pack_c02() {
  python kvhack/tools/pack_v12.py --klt "$KVH_STORE/klt_v1.pt" \
    --kvzap "$KVH_STORE/assets_kvzap.pt" --unit head --fit all \
    --out-dir "kvhack/out/$1" "KVH_FINE=$2" "KVH_COARSE=$3" \
    KVH_PRED=1 KVH_MATCHES=2 KVH_WINDOW=128
}
pack_c02 c02_f20c4 0.20 4
pack_c02 c02_f20hard 0.20 0
pack_c02 c02_f15hard 0.15 0
```

1. **c02_f20c4** isolates prediction against c01_f20c4 in run #44. Compare serialized bytes, item predictions, and codec time on the same prompts. With the same quantized coefficients the decoded cache should agree exactly.
2. **c02_f20hard** isolates the coarse tier against c02_f20c4. This tests whether coarse rows earn their bytes and attention visibility at the established fine budget.
3. **c02_f15hard** changes only the fine fraction against c02_f20hard. It tests the rate/quality trade below 0.20. The supplied 28.6× and dev scores belong to cand_v8g200t128 with K3/V2 tiers. In particular its MRCR dev P of 90.4 makes that split important when comparing arms.

For each arm aggregate raw bytes divided by aggregate archive bytes. Report quality separately on RULER dev2/dev3, LongBench dev and MRCR dev. The hard arms change which keys participate in attention. Their P needs measurement. A same-policy byte control for either hard arm uses its own pack command with `KVH_PRED=0`.

## CPU measurements

The repeat fixture has two layers, three 64-wide heads, 5,300 positions and a 53-token canonical segment. It repeats both the pre-RoPE coefficients and the hidden-state scoring pattern, then applies RoPE at the true positions and converts K/V to bf16. It favors reproducible sparse selection. The independent fixture uses one layer with eight 128-wide heads, 16,384 positions and independent Gaussian KLT coefficients. For reproduction, use `repeated_cache` from test_v12 for the first fixture. For the second, use test_v11's `make_assets(path, 1, 8, 128)` and `make_layer(assets, 0, 16384, rng)` with seed 16684, then draw bf16 hidden states from `torch.randn(1, 16384, 16, generator=rng).bfloat16()`. Both fixtures use the three pack configurations above. Raw bytes are 8,140,800 and 67,108,864 respectively.

| Synthetic input | FINE / COARSE | PRED=0 archive B | PRED=1 archive B | Gain B | Offset B | PRED=1 raw/saved |
|---|---|---:|---:|---:|---:|---:|
| Repeated | 0.20 / 4 | 231,762 | 98,432 | 1,222 | 1,887 | 82.70× |
| Repeated | 0.20 / off | 208,426 | 75,032 | 1,222 | 1,887 | 108.50× |
| Repeated | 0.15 / off | 167,850 | 63,960 | 1,044 | 1,337 | 127.28× |
| Independent | 0.20 / 4 | 1,832,630 | 1,855,972 | 5,271 | 78,284 | 36.16× |
| Independent | 0.20 / off | 1,400,962 | 1,424,240 | 5,271 | 78,284 | 47.12× |
| Independent | 0.15 / off | 1,073,282 | 1,091,248 | 5,267 | 58,147 | 61.50× |

All six predicted caches agreed bit for bit with their corresponding prediction-off reconstructions in fresh CPU instances. At 0.20/4, prediction saved 57.5% of the repeated archive and cost 1.27% on independent coefficients. The codec always sends the requested match streams. Weakly correlated prompts can pay more for the offsets than they save on residuals. Real Qwen rates and dev quality remain open.

## Estimated 16k latency on one RTX 5090

Budget **2–8 s of incremental prediction time** at FINE 0.20, approximately **1.5–5 s to fit, search and encode** and **0.5–3 s to restore**. These are engineering estimates. No GPU timing was taken.

- At n=16,384, 36 layers and eight heads, a global fine fraction of 0.20 gives 3,276 fine slots per head on average, including 128 protected tail slots. Across K and V that leaves 1,813,248 fine-body rows. Even with ragged selection and all 576 units participating, there are at most 7,656 frames. The recurrent decoder executes 256 rank steps. The encoder executes 32 eight-rank strips. All units and frames participate in each pass. The v11 KLT and ragged stream assembly still iterate over layers and heads.
- Two full 12-direction search products per frame cost at most 24.1 GFLOP in the strip pass. The score slab is at most 62.8 MB. With D=128 each padded int16 history or residual bank costs at most 504 MB and the raw side buffers total at most 4.22 MB. The fit also uses a temporary FP32 design matrix of up to 378 MB and batched small solves. The prediction frames, temporaries, model, full cache and CUDA allocator all contribute to peak device memory.
- For budgeting, four taps × up to 251 million padded coefficients gives about one billion tap evaluations per direction of the round trip. At roughly 40–55 bytes of pointwise read/write traffic per tap, plus score masks, reductions and packing, allow about 140–200 GB total. An assumed effective 60–200 GB/s gives roughly 0.7–3.3 s of traffic. The range above also budgets eager kernel launches, gathers, the small solves, data transfers and side deflate. Sparse access or a slow solver can exceed it. At 0.15 there are up to 5,814 frames with the same 256-step sequential depth.
- Adding c01's prior 6–12 s codec planning budget gives **8–20 s for compression, serialization, loading and decompression** at 0.20. For an example with 3–6 s prefill and 512 serial question/generation steps at 20–35 steps/s, that gives roughly **26–52 s per item**. Hard eviction retains full-length masked tensors, so this budget credits no model-decode speedup for dropping coarse slots. The 60 s limit needs isolated 5090 measurement including normal model decode.

## Verification

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest \
  -p no:cacheprovider -q -s kvhack/tests/test_v11.py kvhack/tests/test_v12.py
```

The v11 and v12 CPU suites reported **22 passed in 7.24 s**. The v12 cases cover exact signed integer recovery, a residual of +65,535, causal distinct match offsets, frame boundaries, ragged and empty units, byte-identical v11 archives with prediction off, fresh-instance reconstruction, hard eviction masks, and all three arm packs loaded in isolated processes using fixture assets. At 0.20 with hard eviction the repeated-segment test yielded 208,426 bytes off and 75,032 on, including 23,272 residual payload bytes, 1,222 compressed gain bytes and 1,887 compressed offset bytes.

The evaluated v12 source SHA-256 was `29b8f05171aa5cd51d1da9f94531f712bfd698d89a5dfaaceb91b3501caa72ef`. The v11 source SHA-256 remained `9f81e501732fdf9ba35734598e38edc840ff44432a7cdcc33a28ab5a7993ec26`.
