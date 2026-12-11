# c01 · Soft eviction

## Question and decision rule

Does keeping the low-scored KVzap slots at a coarse KLT step preserve enough question-agnostic recall to reduce the fine fraction below 0.20? Compare the 0.20 arm with packed v10 h20c on the same dev IDs. Its sinks, fine positions, fine steps, tail and fixed basis should agree. The extra rows are the intended change to attention. A lossless coder change also affects bytes and time.

Before the GPU run, require a CPU serialization round trip through fresh compressor instances, exact integer recovery including escapes, complete slot coverage, the predicted global fine count, and agreement with v10 on its surviving positions. Use a separate dense quantization calculation to check the coarse positions.

For the first GPU run, report RULER, LongBench and MRCR separately on complete matching IDs, with identity denominators. Compute ratio as summed raw bytes divided by summed saved bytes. A lower-fine arm reaching 50× and P ≥ 95 on each dev set supports another validation run. If both lower-fine arms miss that joint target, c01 has not demonstrated the proposed trade. The 0.20 pair diagnoses whether adding coarse rows helps or hurts at the same selection threshold. A t_total over 60 s on an isolated 5090 fails the time requirement. A shared H200 run can establish dev quality and bytes, but cannot validate judge latency.

## Representation

The scorer is v10's KVzap-Linear prefill observer. Its global top fraction is taken over the body after the four sink tokens. The 128 protected tail slots per head count toward that fraction. The sink keeps v10's 4-bit row codec. Keys lose RoPE before centering. For every layer, K/V kind and head, the body uses v10's mean, scalar RMS and fixed `head_all` KLT. Fine steps are 1.0 for K and 1.5 for V, halved on the tail. Row normalization is off, as in h20c.

Below the fine cutoff, multiply the corresponding fine step by COARSE. A single extra tier tests the low end of the bit-allocation hypothesis with one additional parameter. All tiers use v10's fixed-variance cutoff on KLT coordinates at their own step. If every coordinate rounds to zero or falls below the cutoff, the slot restores to the head mean. Every layer returns two bf16 tensors in original token order. All slots participate in the softmax. A single bit per non-sink, non-tail head slot identifies the quantizer. The decoder derives tier counts from those bits and reapplies RoPE at the original positions.

Each direction uses one batched matrix product per layer and K/V kind. Only active coordinates enter the integer stream. Consecutive symbols from a single coordinate share a byte distribution. Two signed nibbles fit in a byte, with one reserved code for a literal int16 escape. Run-length deflate handles zeros and local Huffman trees. Fine plus tail and coarse have separate streams, so their individual payload bytes can be counted. This lossless coder replaces the iterative torch rANS path for both tiers. For the 0.20 control, coarse rows are the only intended change to decoded attention inputs. Absolute byte and timing differences from v10 also include the coder. The CPU comparison checks exact bf16 agreement at v10's surviving positions. CUDA batched GEMM can round differently near quantizer boundaries.

**Key-norm restoration is off.** A single gain for a coarse head would amplify a shared mean in slots whose residual rounded to zero. That can raise distractor logits without recovering the missing key direction. The first run measures the effect of restoring rows at their quantized magnitudes. Loss of key norm remains a possible cause if coarse rows receive too little attention.

## CPU rate model

For planning, use independent Gaussian KLT coefficients with a decaying per-head spectrum normalized to mean variance one. Calibrate its slope against the reported v10 per-head rate range, then run the actual integer coder. Budget the protected tail, sinks, mask and per-head statistics separately. This model has no real prompts, KVzap score/energy correlation or cross-token correlation. The three choices of fine fraction are engineering estimates before any GPU P result.

Use K and V spectra proportional to rank^-1.2 and rank^-0.5 respectively. The Gaussian proxy gives about 1.55/1.57 fine payload bits per K/V scalar in long individual coordinate streams. This only approximates v10's reported 1.46–1.53/1.73–1.76 at matched K3/V2 error. Use a random signed permutation basis, an independent per-head mean, bf16 inputs, RoPE and KVzap with random hidden states. Take one layer with eight 128-wide heads at each of 4096, 8192 and 16384 positions, then sum serialized bytes. Try FINE/COARSE of 0.20/4, 0.12/4 and 0.08/5. The 16k timing model will use the number of nibble bytes from the slowest planned arm, host deflate throughput, dense transform FLOPs, and explicit allowances for device work and model time.

## First GPU arms

Each contribution below is bits per **original** K or V scalar. Fine includes the protected tail. Coarse includes escapes. Side includes sinks, mean/scale, the fine mask and the remaining BytesIO archive bytes. The final column estimates the Qwen ratio from these synthetic rates.

| Arm | FINE | COARSE | 4k / 8k / 16k synthetic ratios | Pooled rate arithmetic | Estimated ratio |
|---|---:|---:|---|---|---:|
| c01_f20c4 | 0.20 | 4 | 32.91 / 34.96 / 36.62 | 16 / (0.33672 + 0.10401 + 0.00917) | 35.56× |
| c01_f12c4 | 0.12 | 4 | 44.03 / 47.11 / 49.55 | 16 / (0.20998 + 0.11431 + 0.00915) | 47.98× |
| c01_f08c5 | 0.08 | 5 | 63.71 / 69.63 / 74.08 | 16 / (0.14494 + 0.07086 + 0.00915) | 71.13× |

The first arm matches h20c's fine budget. The second changes only the fine budget relative to the first. The third increases the coarse step as well and tests the high-ratio end. Across the three lengths, each arm started from 117,440,512 bf16 bytes on the one-layer proxy. Saved totals were 3,302,306, 2,447,458 and 1,651,106 bytes. To reproduce the inputs, use the test's `make_assets(path, 1, 8, 128)`, `make_layer(assets, 0, n, rng)` and generator seed `300 + n`. Draw the scorer's bf16 hidden states from `torch.randn(1, n, 16, generator=rng)` after the K/V draw. Use one BytesIO archive per length. A 36-layer archive amortizes some of this one-layer framing.

Pack from the repository root with the controller's populated KVH_STORE.

```sh
pack_c01() {
  python kvhack/tools/pack_v11.py --klt "$KVH_STORE/klt_v1.pt" --kvzap "$KVH_STORE/assets_kvzap.pt" \
    --unit head --fit all --out-dir "kvhack/out/$1" \
    KVH_STEP_K=1.0 KVH_STEP_V=1.5 "KVH_FINE=$2" "KVH_COARSE=$3"
}
pack_c01 c01_f20c4 0.20 4
pack_c01 c01_f12c4 0.12 4
pack_c01 c01_f08c5 0.08 5
```

For sbench, use `SB_CANDS="c01_f20c4=out/c01_f20c4 c01_f12c4=out/c01_f12c4 c01_f08c5=out/c01_f08c5"`. The packer bakes FINE, COARSE, STEP_K, STEP_V, TAILSTEP, SINK and TAIL from their KVH settings. It fixes the asset path to the adjacent assets.pt.

## 16k time budget

Estimate **6–12 s for compression, serialization, loading and decompression combined** on a 5090. The timed model work must fit in the remaining 48–54 s. The earlier 24 s compress / 18 s decompress came from a different rANS implementation with five runs sharing an H200. Those timings give no direct speedup measurement for c01.

- At 16,384 tokens the two dense KLT passes total about 0.62 TFLOP, counting two FLOPs per multiply-add. At an assumed 2 TFLOP/s effective FP32 batched-matrix throughput that takes 0.31 s. Active-column indexing and pointwise passes are the larger device cost. An allowance of 200 GB of effective traffic at 100 GB/s gives 2 s. Both throughputs and the traffic allowance are modeling assumptions.
- The 0.20 proxy sent 194,358,528 nibble bytes to deflate when scaled to 36 layers, about 389 million symbols across K and V. The full 16k cache has 1.21 billion scalars. On the local CPU, three one-layer host-codec repetitions scaled by 36 gave 1.25–1.43 s deflate and 0.36–0.37 s inflate. Doubling the larger host times gives a 3.6 s allowance. The upper end of the codec budget provides about 6 s more for launches, synchronizations, transfers, archive handling and uncertainty. The implementation processes one layer and K/V kind at a time.
- For an example with 512 serial question/decode steps, estimate **24–44 s total**. A 16k Qwen3-8B prefill costs roughly 340 TFLOP including causal attention, or 3–6 s at an assumed 60–120 TFLOP/s. Full-cache decode at an assumed 20–35 steps/s takes 15–26 s. More generated tokens, slow host zlib, a different spectrum or GPU contention can exhaust the budget. For the actual run, compare the codec estimate with isolated 16k times and add the corresponding full-cache prefill and decode times. Under the supplied 3–4× device slowdown, 12 s of idle-H200 model time alone could consume 48 s on a 5090.

The synthetic rate model omits score-dependent spectra and token correlations. Real heads with many active coarse axes or fine escapes can raise bytes and CPU coding time. Conversely, dropping all coarse residuals can give a high ratio while many visible slots carry the same value. Full-length attention can dilute a useful fine match and increases decode cost relative to v10. The dev P values, real serialized ratio, peak GPU allocation and slowest-item 5090 time are open measurements.

## CPU checks

Local Python 3.12.11, torch 2.15.0, zlib 1.2.12. The codec source SHA-256 was `9f81e501732fdf9ba35734598e38edc840ff44432a7cdcc33a28ab5a7993ec26` on worktree base `7d2fe11`.

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider -q -s kvhack/tests/test_v11.py
```

```text
CPU synthetic n=769 original=113393664 saved=4684377 sink=1152 fine_body=7200 tail=36864 coarse=176256
9 passed in 3.82s
```

The 36-layer fixture uses eight KV heads and 128 dimensions, with bf16 inputs and an actual BytesIO save/load. All restored slots were finite. The integer test covered the full int16 range, an odd final nibble and empty streams. Other checks covered v10's surviving rows, forced tails, mean-only coarse heads, a dense coarse reference and a fresh isolated Python interpreter loading the packed decoder. All three arm commands also ran on generated fixture assets and each produced a 16,904-byte standalone compress.py.
