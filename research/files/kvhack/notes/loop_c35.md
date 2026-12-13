# c35. Lexical context for the three-pass coder

## Decision before measurement

Compare 0.20 without norm restoration, 0.18 with K row restoration and 0.16 with K row restoration. Both sides use k16v15, KVzap, a 128-token half-step tail, previous-layer VK weights, 16 prediction buckets, three passes, archive tables, pack2 and side coding. Only `KVH_CTX_LEX` changes. Pool original bytes and whole `torch.save` archive bytes separately before dividing. Report both the fractional byte saving `1 - lexical_bytes / control_bytes` and the pooled ratio gain `control_bytes / lexical_bytes - 1`.

Stop if the pooled synthetic byte saving across all nine pairs is below 2%. Do not select a favorable subset or tune the synthetic workload. A synthetic pass would only justify real measurement. For each keep, use the option only if every LongBench dev, RULER dev2 16k and MRCR dev item has identical generated output, scores and decoded K, V and mask bytes to its control, the pooled ratio gain is at least 2%, assets.pt is at most 100 MiB (104,857,600 bytes), and the largest same-item sum of compression and decompression on RULER 16k is at most 15 s on H200. An incomplete run gives no decision.

## Method

The question-agnostic harness passes the prefill context alone as `info["input_ids"]`. The local v5 and v10 reconstruction paths also use that field. There is no separate official judge source in this checkout. If IDs are absent, compare the bytes of layer-0 V rows across all heads. Ignore sinks. Encode only anonymous repeated-token classes, reserving zero for singletons. One DEFLATE stream of class indices serves all layers, heads and kinds. With no repeats the archive needs no new field.

For each layer, reuse the K/V keep mask to search by head, class and original position. Number kept rows from zero within each head. Pass one has no lexical context. For rows equal to two modulo four, look back only among multiples of four. For odd rows, look back among even rows. Use the closest strictly earlier matching position among these already decoded anchors. The sign of its reconstructed coefficient selects one of three additional copies of the existing context table (negative, zero or positive). Missing matches retain the original table. This includes rows without a right temporal neighbor. The lookup changes neither signed symbols nor feedback. It introduces no weights, extra GEMM, floating-point reduction or serial row loop.

## CPU design

Fit the previous-layer predictor and linear temporal weights on six separate 2,048-token synthetic windows. Test one held-out window each at 4,096, 8,192 and 16,384 tokens with increasing amounts of repeated eight-token boilerplate (none, one quarter and one half of blocks). Sample other tokens from a Zipf distribution. Use 12 layers, four heads, width 64, bf16 K/V, RoPE, unequal component variances, token-only first-layer projections and a decaying lexical component in later layers. Include local smooth signal, shared position signal, per-layer noise and overlapping but unequal score masks. Compare all three keeps on each window. Charge the shared stream, extra archive tables, masks, norm payloads, padding and serialization. These are synthetic assumptions, not measured Qwen correlations or GPU timings.

## CPU result: stop

**Do not enable c35.** The nine control archives totaled 12,213,041 bytes. The lexical archives totaled 12,272,241 bytes, an increase of 59,200 bytes. Pooled byte saving was **−0.484728%**, below the 2% cutoff. The pooled compression ratio fell from 86.543933× to 86.126455× (−0.482389%). All nine decoded caches matched byte for byte.

| Tokens | Keep | Control bytes | Lexical bytes | Class stream included in lexical bytes |
|---:|---:|---:|---:|---:|
| 4,096 | 0.20 | 682,857 | 694,505 | 4,529 |
| 4,096 | 0.18 | 640,553 | 652,649 | 4,529 |
| 4,096 | 0.16 | 581,033 | 593,513 | 4,529 |
| 8,192 | 0.20 | 1,268,585 | 1,277,033 | 8,027 |
| 8,192 | 0.18 | 1,187,113 | 1,196,777 | 8,027 |
| 8,192 | 0.16 | 1,068,201 | 1,079,529 | 8,027 |
| 16,384 | 0.20 | 2,448,425 | 2,442,665 | 12,441 |
| 16,384 | 0.18 | 2,287,721 | 2,285,481 | 12,441 |
| 16,384 | 0.16 | 2,048,553 | 2,050,089 | 12,441 |

The class streams cost 74,991 bytes. Subtracting only those payloads leaves a net reduction of 15,791 bytes elsewhere, including the changed tables and framing. A possible explanation is that the sign of an earlier occurrence carries little additional information after the existing predictor and temporal passes, especially in deeper layers. The byte counts alone do not isolate that effect.

Reproduce with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -p no:cacheprovider -q -s kvhack/tests/test_v10_lex.py` on CPU (Python 3.12.11, PyTorch 2.15.0). The synthetic fit uses seeds 0 through 5 and the held-out windows use seed 3500 plus length. The test checks equal packed assets within each pair. In separate-process tests at all three keeps the layer-0 V fallback reproduced the control cache, and the ID path yielded the same rANS streams as the fallback. The v10, packer, DPCM probe and rANS suites passed 195 tests, including the 726, c28, c29, c30 and pre-change c33 fingerprints.

## Paired driver

`bash kvhack/tools/loop_c35.sh` expects an existing H200 allocation, cached dev data, `KVH_STORE`, `KVH_DATA`, `KVH_C28_WEIGHTS` and `KVH_C29_TEMPORAL`. `SB_DATA2` defaults to `kvhack/data` and holds `bench2/` and `mrcr/`. The script packs six arms, checks identical paired assets, and records per-item comparisons and aggregate decisions in a fresh `out/c35.*` directory. It compares the actual cache used for generation outside the timed calls. The gate uses unrounded byte totals and same-item timing sums.

CPU driver fixtures verified all six packs. Simulated checks accepted exactly 2% ratio gain, 100 MiB and 15 s with separate timing maxima on different items, and rejected a changed prediction, a changed mask, insufficient gain, 100 MiB plus one byte and 15.0001 s. No H200 run, real asset measurement or generated-output claim was made. The CPU stop rule applies.

## Outcome

Stopped at the CPU gate: the option made pooled synthetic archives 0.48 % larger, below the 2 % rule. The code is not
merged into v10; the full change (v10.py, pack_v10.py, the test and the runner) is kept in `loop_c35.patch` next to
this note, so it can be applied with `git apply` if real-text data ever argue for it.
