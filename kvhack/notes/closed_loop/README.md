# Two-layer prediction with quantized feedback at each layer

[Experiment #241](https://github.com/Smallfu666/compress-loop/issues/241) · [Codec](../../solutions/closed_loop.py) · [Evaluation](run.py) · [Independent decoding](diagnose.py)

**On 39 public RULER items, 461.59× and P 5.83 fell short of P 95.** [#239](../context_ar2/README.md) reached 530.32× and P 35.23 on the same items. The new codec sent 15,565,872 more bytes and recorded 0 wins, 23 ties and 16 losses. It offered no improvement. We did not submit it.

## Same items and packet sizes

The unmodified [harness](../../harness.py) compressed only the chat prefix and context before adding the question. P = 100 × total candidate score / full-model total on the same items, including full-model zeros. Each method generated fresh answers on the same items. All three codecs had identical `torch.save` sizes per item.

[Round 1](https://github.com/Smallfu666/compress-loop/issues/241#issuecomment-7868616450) used 4K, seed `kvh`, 1 item per task and skip 8. The full model scored 13, AR0 and AR1 each scored 1, and AR2 scored 2.3333. All three codecs reached 430.06×.

[Round 2](https://github.com/Smallfu666/compress-loop/issues/241#issuecomment-7868776683) froze parameters, kept the seed and items per task, and used skip 13. The 39 content hashes had no overlap with round 1 and matched all 39 in #239. We checked actual lengths, raw bytes and per-item full-model scores across runs. Earlier studies had used these public items.

| Nominal length | Full model | AR0 (none) | AR1 (one layer) | AR2 (two layers) | AR2 P | Ratio for all three |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 12 | 0 | 0.10 | 1.10 | 9.17 | 430.09× |
| 8K | 13 | 0 | 0 | 0 | 0 | 457.70× |
| 16K | 11 | 0 | 0.25 | 1.00 | 9.09 | 471.38× |
| **Total** | **36** | **0** | **0.35** | **2.10** | **5.83** | **461.59×** |

AR2 had 2 wins, 36 ties and 1 loss against AR1. Only three items differed. AR2 gained one point each on `niah_single_1` and `qa_1` and lost 0.25 on `niah_multivalue`. This is too little evidence for a consistent benefit from the extra layer.

Actual prefixes ranged from 2,311 to 22,282 tokens. A post hoc check on the 24 items within 4,096–16,384 tokens gave AR2 1.10 / 23 (463.73×, P 4.78) and #239 8.9167 / 23 (550.43×, P 38.77). The main table retains all 39 items.

Raw BF16 KV totaled 55,442,276,352 bytes. Each codec sent 120,110,947 bytes. Contest rules count fixed assets separately.

| Codec | P | Fixed asset bytes | Ratio including assets once per batch | Slowest item (s) |
|---|---:|---:|---:|---:|
| AR0 | 0 | 7,294,661 | 435.16× | 4.98 |
| AR1 | 0.97 | 55,301,959 | 316.07× | 6.12 |
| AR2 | 5.83 | 77,592,263 | 280.43× | 5.87 |

## Changes to prediction

[#237](../palu_ar2/README.md) combined the entire prediction chain into one linear decoder. [#239](../context_ar2/README.md) reconstructed a PCA cache before predicting its errors, with different history precision at encoding and decoding. Here we predict full K and V directly for each layer and feed back quantized reconstructions during training, encoding and decoding.

1. Preserve the first position exactly. Elsewhere, undo RoPE on K and concatenate each layer's K and V into 2,048 dimensions. Subtract per-layer calibration means and weight heads by variance and the gradient of continuation loss with respect to each head's KV.
2. AR2 uses the previous two reconstructions, AR1 uses the last one and AR0 predicts zero. The first layer has no history and the second has at most one layer. Fit rank-160 reduced-rank regression with regularization equal to 0.05 times the mean Gram diagonal. Store predictors and residual bases in FP16.
3. Apply truncated SVD to each layer's prediction residual. The first fitting pass allocates bits nearly evenly across layers. The second uses the first pass's energy spectra to allocate 0 to 4 bits by expected reduction in Gaussian quantization distortion, then refits. AR2 retains 9 to 111 directions per layer. Of 2,148 directions, 1,880 use just one bit.
4. Each token after the first gets 2,432 bits (304 bytes) across all layers, about 0.033 bit per original scalar. Each item adds 147,456 bytes for the first position plus serialization overhead. Aggregate ratios divide total byte counts. Decoding expands all positions, so ratios measure transfer size.

Each codec trained separate fixed assets of different sizes. Matching packet sizes controls transfer cost per item. Changing history also refits bases and reallocates bits, so the comparison cannot isolate a regression coefficient's effect.

## Sources of error

We measured AR2 layer by layer on a separate contiguous span of 4,096 WikiText-2 training tokens (indices 16,384–20,479). We fixed decoded history and varied only the current layer's reconstruction. The denominator is signal energy after subtracting each layer's calibration mean. We excluded the first position and measured K before rotation.

| Current layer reconstruction | K normalized squared error | V normalized squared error |
|---|---:|---:|
| Prediction alone | 0.40844 | 0.60160 |
| Plus floating-point projection onto retained directions | 0.22708 | 0.48290 |
| Plus quantized projection onto retained directions | 0.26044 | 0.53174 |

For V, current-layer quantization adds about 0.049 error. Even floating-point coefficients on retained directions leave 0.483. This single passage still reflects earlier layers' quantization, so it cannot predict generation scores with floating-point coefficients. [Round 1](https://github.com/Smallfu666/compress-loop/issues/241#issuecomment-7868616450) used a different passage and an uncentered denominator, precluding direct comparison.

A separate process loaded a 1,394,125-byte packet onto the CPU and moved it to the fixed assets' device. It loaded no model, text or original KV. The SHA-256 of all BF16 K and V matched the encoder's reconstruction, `d202d210f71afa684829a2c567e6a07f2be960520e1d5de00ab70201368ed127`. Calibration and runtime RoPE implementations had zero maximum difference in both directions over 16,384 synthetic positions.

## Related work and trade-offs

The winner's source code and slides were unavailable. We tested the hypothesis that the previous two layers can predict the next layer with an SVD residual correction.

- [Palu](https://arxiv.org/abs/2407.21118) factorizes projection weights and chooses ranks using Fisher information. We adapted sensitivity-based allocation to SVD on calibration KV residuals. Decoding uses no model weights.
- [AQUA-KV, Appendix D, Table 5](https://arxiv.org/html/2501.19392#A4.T5) predicts V from reconstructed current K and previous V by default. Llama 3.2 3B averaged 44.26 on LongBench by default and 44.42 with two-layer inputs. We predict K and V jointly and compare against AR1 to test the extra layer.
- [xKV](https://arxiv.org/abs/2503.18893) exploits aligned singular directions across adjacent layers. [BellowsKV](https://arxiv.org/abs/2610.35023) found that at equal memory, narrowing a shared representation hurt more than reducing precision. A wider representation shared across layers merits testing. Here each layer selects a few directions independently.
- [KVTC](https://arxiv.org/abs/2511.01815) combines transforms, adaptive quantization and entropy coding. We used fixed-width packing without entropy coding to match packet sizes exactly. [LowRAM](https://arxiv.org/abs/2611.07025) predicts V from K and corrects the hardest positions, suggesting unequal budgets across positions.
- [PrismCache](https://arxiv.org/abs/2612.18227) separates static maps from piecewise affine corrections. Contest rules restrict decoder access to model weights. A future test could learn maps from calibration data and count dynamic corrections in packet bytes.
- [PiedPiperKV's Healing training](https://arxiv.org/pdf/2612.15818) freezes the model and uses full-cache logits and hidden states to train a representation shared across 16 layers. It reports retaining 96.9% of mean LongBench scores across three models at 47×. These figures do not translate directly to Qwen3-8B, contest P or serialized ratios. Table 6 keeps the first 4 and last 64 positions intact. The last 64 alone cap 4K, 8K and 16K ratios at 64×, 128× and 256× even if all other positions cost nothing.

A future experiment could compare standard SVD with block bases distilled from continuation distributions at equal transfer cost. Keep only the first position intact and quantize the rest. Measure output KL divergence outside calibration data before paired generation. We have not implemented this distillation.

## Reproduction

The [#242 merge](https://github.com/Smallfu666/compress-loop/commit/9dbf1b07b1222093372f9cba9b6d1ceeb6446a6a) covered calibration and 13 items. The [#243 merge](https://github.com/Smallfu666/compress-loop/commit/3efede866c4995f76c56b6ffbdece9d6dbc90cb3) added independent decoding and AR0 on 39 items and can run both rounds. Use [#239's pinned data and environment](../context_ar2/README.md#reproduction) without v17 assets. We used an H100 80 GB, CUDA 12.6, PyTorch 2.12.1+cu126, Transformers 5.12.1 and PyTorch seed 241. Take the first 8 blocks of 2,048 WikiText-2 training tokens. In each of the first 7, use 1,792 prefix positions and estimate continuation loss gradients on the last 256. Excluding first positions leaves 12,537 fitting rows. Reserve the final block's 1,791 rows for diagnostics. Retraining may vary slightly by hardware. See the [round 2 log](https://github.com/Smallfu666/compress-loop/issues/241#issuecomment-7868641511) for original asset hashes.

Run from the repository root with sibling `model` and `data` directories. Output directories must not exist yet.

```sh
export AR_MODEL="$PWD/../model" KVH_DATA="$PWD/../data" PYTHONPATH=kvhack
export KVH_AGNOSTIC=1 KVH_MASKMODE=normal HF_HUB_OFFLINE=1
unset KVH_SDPA
d=kvhack/notes/closed_loop
python -u "$d/run.py" --bits 2432 --assets ../assets241
python "$d/diagnose.py" encode ../assets241/ar2.pt ../probe241
env -u AR_MODEL -u KVH_DATA python "$d/diagnose.py" decode ../assets241/ar2.pt ../probe241
python -u "$d/run.py" --bits 2432 --assets ../assets241 --confirm
```

Check the decoded hash against the encoder's `expected`. The main evaluation used two independent instances in one process. The separate process verified only the WikiText packet above. We did not test the official hidden set or an RTX 5090.
