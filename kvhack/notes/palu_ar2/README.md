# Two-layer prediction with low-rank residuals

[Experiment #237](https://github.com/Smallfu666/compress-loop/issues/237) · Post-contest research · No leaderboard submission

## Results

**Two-layer prediction met the compression target but missed the quality threshold.** Ratios ranged from 451.59× to 510.67× across 26 items with actual contexts of 2,250–5,203 tokens. P was 22.84, or 72.16 points short of 95. We ran only the preregistered experiment. The team's official result remains [#1434](../../../RESULTS.md).

| Method | Total over 26 items | P | Cache ratio | Including assets once | Slowest item (s) |
|---|---:|---:|---:|---:|---:|
| Full model | 25.9000 | 100.00 | 1.00× | 1.00× | 4.434 |
| Direct SVD | 4.8667 | 18.79 | 492.92× | 214.79× | 5.293 |
| One-layer prediction + residual | 5.4167 | 20.91 | 492.92× | 154.26× | 5.317 |
| Two-layer prediction + residual | 5.9167 | 22.84 | 492.92× | 154.26× | 5.112 |

All three codecs produced identical packet sizes per item. Each serialized 14,653,292,544 raw bytes into 29,727,690 bytes. Fixed assets took 38,493,445, 65,261,435 and 65,261,435 bytes, respectively. Two-layer encoding plus decoding took at most 0.049 seconds. These ratios measure serialized size. Decoding restores the full KV cache, so equivalent inference memory savings remain unproven.

Against one-layer prediction, two-layer prediction had 3 wins, 19 ties and 4 losses, gaining 0.5 in total score and 1.93 in P. Against direct SVD it had 3 wins, 21 ties and 2 losses, gaining 4.05 in P. A few items determined the ranking. This sample cannot establish a consistent advantage.

### Diagnostics

| Method | K before → after residual | V before → after residual |
|---|---:|---:|
| Direct SVD | 1.0000 → 0.3191 | 1.0000 → 0.5907 |
| One layer | 0.4049 → 0.3338 | 0.6985 → 0.6166 |
| Two layers | 0.4212 → 0.3289 | 0.7245 → 0.6046 |

We measured layers 3–36 on a held-out WikiText segment. Error is mean squared error divided by mean squared signal in standardized coordinates. Before adding the current residual, prediction uses reconstructed layers or a zero vector for direct SVD. Residuals recovered some signal for two-layer prediction, but direct SVD had the lowest final errors. The low-dimensional two-bit representation may lose retrieval details. We could not isolate the step responsible.

<details>
<summary>Scores summed over two items per task across 13 tasks</summary>

| Task | Full | Direct | One layer | Two layers |
|---|---:|---:|---:|---:|
| niah_single_1 | 2 | 2 | 1 | 2 |
| niah_single_2 | 2 | 1 | 2 | 0 |
| niah_single_3 | 2 | 0 | 0 | 0 |
| niah_multikey_1 | 2 | 0 | 0 | 2 |
| niah_multikey_2 | 2 | 0 | 0 | 0 |
| niah_multikey_3 | 2 | 0 | 0 | 0 |
| niah_multivalue | 2 | 0 | 0.25 | 0 |
| niah_multiquery | 2 | 0 | 0.5 | 0.25 |
| vt | 2 | 0 | 0 | 0 |
| cwe | 1.9 | 0.2 | 0 | 0 |
| fwe | 2 | 0.6667 | 0.6667 | 0.6667 |
| qa_1 | 2 | 0 | 0 | 0 |
| qa_2 | 2 | 1 | 1 | 1 |

</details>

[Run log](https://github.com/Smallfu666/compress-loop/issues/237#issuecomment-7847666313) at commit `ba3b004`. Job 535114 completed 104 generations in 315 seconds with peak PyTorch allocation of 28.44 GiB. Job 535111 was canceled in the queue and never ran. The original harness and submitted files were unchanged.

## Research question

At equal packet sizes, can we keep every position, predict each layer from the previous two reconstructions and add compressed residuals to achieve 400–600× and P ≥ 95 while beating direct SVD and one-layer prediction on the same items?

[Palu](https://arxiv.org/abs/2407.21118) factorizes K and V projection weights offline. We adapted its offline dimensionality reduction and grouped quantization, applying SVD to prediction residuals from real caches. Model weights stayed fixed. The winning code and parameters were unavailable for comparison.

## Encoding and decoding

1. Keep token 0 in BF16. Undo RoPE on the remaining K and leave V in its original coordinates. Normalize K and V separately using training vector means and per-head RMS.
2. Skip prediction for the first two layers. From the third onward, fit reduced-rank ridge regression per layer. Direct SVD predicts zero. AR1 uses the previous layer at rank 96. AR2 concatenates the previous two layers and uses rank 64. This matches parameter counts but varies both history length and rank.
3. Compute calibration residuals from original layers. Concatenate each token's residuals across 36 layers and apply randomized truncated SVD. Keep 640 K and 384 V dimensions, with 8 KV heads per group. Orthogonalize using the full reconstruction map and rotate to the principal axes of calibration coefficients. Store residual bases in int8 and predictors in FP16.
4. Project the full cache by least squares onto the actual quantized decoder basis. Store separate FP16 scales for K and V and 1,024 two-bit coefficients per token. Decode sequentially with `x̂[l] = predictor(x̂[l−2], x̂[l−1]) + residual[l]`, then restore means, scales and K's RoPE. The decoder has no access to the original cache, token IDs or question.
5. Raw KV takes `36 × 2 × 8 × 128 × 2 = 147,456` bytes per token. Payload size is `147,456 + 260 × (n−1)` bytes plus serialization overhead. The run aborts if actual `torch.save` sizes differ across codecs for any item. We count fixed assets outside the model separately for each codec and report ratios including them once per batch.

All three decoders apply a low-rank linear map plus a fixed offset. Prediction changes the selected subspace while preserving the transmitted degrees of freedom. Lower prediction error still requires verification on paired generation results.

## Reproduction

Use [run.py](run.py) and [palu_ar2.py](../../solutions/palu_ar2.py). Prepare these public snapshots with model files in `AR_MODEL` and both datasets under `KVH_DATA` at the relative paths shown.

| Source | Revision | File or purpose |
|---|---|---|
| Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` | BF16 model and tokenizer |
| Salesforce/wikitext | `b08601e04326c79dfdd32d625aee71d232d685c3` | `wikitext-2-raw-v1/train-00000-of-00001.parquet` |
| simonjegou/ruler | `24adceac8a0e6532936e8d721cd9e9084d2e4686` | `4096/test-00000-of-00001.parquet` |

Run from the repository root with sibling `model` and `data` directories. The output directory `AR_OUT` must not exist yet. The original run used an H100 80 GB, PyTorch 2.12.1+cu126, Transformers 5.12.1 and PyArrow 24.0.0.

```sh
export AR_MODEL="$PWD/../model" KVH_DATA="$PWD/../data" AR_OUT="$PWD/../outputs"
export KVH_AGNOSTIC=1 KVH_MASKMODE=normal HF_HUB_OFFLINE=1
unset KVH_SDPA
PYTHONPATH=kvhack python -u kvhack/notes/palu_ar2/run.py
```

Use seed 237 and the first eight 2,048-token blocks of WikiText-2 training data. Fit on seven and measure standardized error on the eighth, excluding the first token and the first two layers. Checks cover K's RoPE round trip, two-bit packing order, lengths 1 and 17, first-token integrity, decoder state and residual addition.

Tokenizing the calibration text before splitting it triggers a length warning for the whole sequence. The model sees only 2,048 tokens at a time. Excluding first tokens leaves 14,329 fitting positions and 2,047 diagnostic positions.

The original [harness](../../harness.py) used 2 items per task across 13 public RULER 4K tasks (`seed=kvh`, `skip=8`). It compressed context before adding the question. P = 100 × total candidate score / full-model total on the same items, including full-model zeros. The team had used this small public sample before. It covers neither 8K and 16K contexts nor long documents or multi-turn conversations.
