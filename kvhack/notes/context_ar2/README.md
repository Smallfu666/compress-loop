# Does two-layer prediction help when repeated contexts share KV?

[Experiment #239](https://github.com/Smallfu666/compress-loop/issues/239) · Post-contest Qwen3-8B research · No submission

**The 39 public RULER confirmation items yielded 530.32× and P 35.23.** The cache ratio met the 400–600× target, but quality fell short of P 95. Counting fixed assets once per batch reduced the ratio to 284.16×.

Two-layer prediction (AR2) and direct SVD matched in both packet size and score on every one of the 13 development items. Confirmation compared only the selected AR2 configuration with the full model, so its advantage over direct SVD on those items remains unknown.

## Evaluation

The [harness](../../harness.py) compressed only the chat prefix and context, then added the question and decoded greedily. Each round reran the full model on the same items.

- **P** = 100 × total candidate score / total full-model score, including items where the full model scored zero.
- **Cache ratio** = total raw BF16 KV bytes / total `torch.save` packet bytes. We also count fixed assets once per batch in a separate column. Decoding expands all positions, so the transfer ratio does not measure inference memory savings.

## Three development rounds

Each round used the same 13 items, 1 per task. The full model scored 13 each time. Raw KV totaled 7,345,815,552 bytes. Settings give trailing window length, quantization step and correction rank, in order. Window 0 treats positions independently. Rank 0 skips correction. Positive ranks default to AR2. `direct` disables prediction and `weighted` gives important positions higher precision.

| Round | Settings | Total | P | Cache ratio | Including assets once | Slowest item (s) |
|---|---|---:|---:|---:|---:|---:|
| 1 | `0:7:0` | 6.90 | 53.08 | 348.56× | 65.80× | 6.53 |
| 1 | `2:4.8:0` | 5.20 | 40.00 | 440.48× | 68.50× | 7.50 |
| 1 | `2:4.8:6` | 5.20 | 40.00 | 370.80× | 66.55× | 7.98 |
| 1 | `4:6.4:6` | 7.40 | 56.92 | 349.58× | 65.84× | 8.45 |
| 2 | **`12:8.2:2`** | 6.75 | 51.92 | 457.61× | 68.90× | 8.37 |
| 2 | `12:8.2:2:direct` | 6.75 | 51.92 | 457.61× | 68.90× | 8.31 |
| 2 | `12:8.2:0` | 6.50 | 50.00 | 490.00× | 69.59× | 7.69 |
| 2 | `12:5:2` | 9.00 | 69.23 | 253.69× | 61.46× | 5.88 |
| 3 | `12:10.5:2:weighted` | 7.00 | 53.85 | 335.90× | 65.33× | 7.84 |
| 3 | `12:14:2:weighted` | 2.32 | 17.82 | 369.95× | 66.52× | 7.64 |
| 3 | `12:10.5:0:weighted` | 6.20 | 47.69 | 353.04× | 65.96× | 6.47 |

In round 2, AR2 and direct SVD each sent 16,052,504 bytes and tied on all 13 items. Compared with no correction at the same window and step, both improved only on `niah_multivalue`, from 0.50 to 0.75. Reducing the step to 5 gave the highest score but cut the ratio to 253.69×. All three round 3 settings fell short of 400×.

Public logs for [round 1 `bad955e`](https://github.com/Smallfu666/compress-loop/issues/239#issuecomment-7848309979), [round 2 `a5b574e`](https://github.com/Smallfu666/compress-loop/issues/239#issuecomment-7848498108) and [round 3 `8d53af3`](https://github.com/Smallfu666/compress-loop/issues/239#issuecomment-7848638986).

## Round 4 confirmation

Before round 3 we agreed to select the highest development P among AR2 settings at 400–600×. Only `12:8.2:2` qualified. [Round 4 `d3517d1`](https://github.com/Smallfu666/compress-loop/issues/239#issuecomment-7848835650) ran that fixed setting and the full model once each on 13 items at each of three lengths. We did no tuning on confirmation results.

| Length | AR2 total / full-model total | P | Cache ratio | Including assets once | Slowest item (s) |
|---|---:|---:|---:|---:|---:|
| 4K | 5.3667 / 12 | 44.72 | 459.58× | 68.97× | 8.45 |
| 8K | 3.9667 / 13 | 30.51 | 520.89× | 130.18× | 8.65 |
| 16K | 3.3500 / 11 | 30.45 | 554.57× | 217.36× | 9.07 |
| **All** | **12.6833 / 36** | **35.23** | **530.32×** | **284.16×** | **9.07** |

Raw KV totaled 55,442,276,352 bytes and packets totaled 104,545,075 bytes. AR2 had 0 wins, 11 ties and 28 losses against the full model. On each of `niah_single_2` and `niah_single_3`, the full model got all three items right and AR2 scored zero on all three.

Development overlapped the 26 4K items in [#237](../palu_ar2/README.md). None of the 39 confirmation content hashes matched those 26, but both samples came from the same public distribution and may share background passages. The experiments used different items and bases, so the P difference cannot establish a paired improvement.

## Compression

1. [Shared KV](../../solutions/context_ar2.py). Preserve token 0 exactly. Group other positions by the token IDs ending at each position. With window 12, positions sharing the last 12 tokens share mean K and V. Undo rotary position embeddings (RoPE) before averaging K and reapply them per position after expansion. Packets include the first token, compressed group KV, required group indices, optional correction factors and serialization metadata. They omit the source text.
2. [Fixed PCA bases](../../solutions/v17_pca_allpos.py). For each 18-layer block, project K and V separately to 1,280 and 1,024 dimensions respectively, quantize and encode with rANS. Round 3 used a fixed linear context scorer. Each group took the maximum score across positions, layers and heads. The top 15% used a step near 2.8. Packets included selection flags.
3. [Low-rank correction](../../solutions/corrections.py). Decode shared KV and compute each position's difference from original KV. From the third layer of each 18-layer block, AR2 predicts the current difference using the previous two differences and the first 64 PCA directions, with regularization 0.05 and prediction scale 0.75. Project the remaining error onto the PCA basis, apply truncated SVD per item and send two FP16 factors. Direct SVD skips prediction. The encoder uses original differences while the decoder has only reconstructions, so truncation errors can accumulate across layers.

## Reproduction

Use [run.py](run.py) and [boundary.py](boundary.py) at `d3517d1`. The run used an H100 80 GB, CUDA 12.6, PyTorch 2.12.1+cu126, Transformers 5.12.1 and PyArrow 24.0.0. Load the model in BF16 and the tokenizer from the same snapshot. Use PyTorch seed 239 and RULER sampling seed `kvh`. CUDA parallel summation order can cause small floating-point differences across runs.

| Public source | Pinned revision | Location |
|---|---|---|
| Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` | `$AR_MODEL` |
| simonjegou/ruler | `24adceac8a0e6532936e8d721cd9e9084d2e4686` | `$KVH_DATA/{4096,8192,16384}/test-00000-of-00001.parquet` |
| Salesforce/wikitext | `b08601e04326c79dfdd32d625aee71d232d685c3` | `$KVH_DATA/wikitext-2-raw-v1/train-00000-of-00001.parquet` |

Download [v17 assets `p1-h-assets-20261213`](https://github.com/Smallfu666/compress-loop/releases/tag/p1-h-assets-20261213). The original file is 90,565,941 bytes with SHA256 `f1ced1ca0886e54a909253f11d1de82d54aafe2518c5919845caa88ffa485d86`. Run from the repository root with no other `KVH_PCA_*` variables set. The first three rounds default to 4K, `skip=8` and 1 item per task.

```sh
export AR_MODEL="$PWD/../model" KVH_DATA="$PWD/../data" KVH_PCA_ASSETS="$PWD/../assets.pt"
export PYTHONPATH=kvhack KVH_AGNOSTIC=1 KVH_MASKMODE=normal HF_HUB_OFFLINE=1
unset KVH_SDPA
run=kvhack/notes/context_ar2/run.py
python -u "$run" --arms 0:7:0,2:4.8:0,2:4.8:6,4:6.4:6
python -u "$run" --arms 12:8.2:2,12:8.2:2:direct,12:8.2:0,12:5:2
python -u "$run" --arms 12:10.5:2:weighted,12:14:2:weighted,12:10.5:0:weighted
python -u "$run" --arms 12:8.2:2 --skip 13 --lengths 4096,8192,16384 --per-task 1
```

### Independent decoding after confirmation

The main evaluation used two independent instances in one process. We then encoded and decoded the first 2,048 WikiText-2 training tokens in separate processes. AR2 and direct SVD packets each took 861,616 bytes. The decoder loaded no model and read the original KV only after decoding both packets. Both preserved the first token bit for bit. For remaining positions, normalized mean squared error (NMSE) divides summed squared reconstruction error by summed squared original signal, separately for K and V.

| Tensor | AR2 NMSE | Direct SVD NMSE | Elements that differed between reconstructions |
|---|---:|---:|---:|
| K | 0.04666315 | 0.04665432 | 57,339,176 |
| V | 0.37372455 | 0.37368293 | 61,278,031 |

The two methods reconstructed different KV. AR2 had slightly higher errors for both tensors on this passage. This diagnostic measures reconstruction only and does not affect RULER scores. Use an output directory that does not yet exist.

```sh
check=kvhack/notes/context_ar2/boundary.py
python "$check" encode ../kv-check 12:8.2:2
python "$check" decode ../kv-check 12:8.2:2
```
