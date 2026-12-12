# Sparse integer counts for retained KV pairs

Issue #105. P11 adds a summary KV vector to recover the lost attention mass. This diagnostic leaves the retained vectors unchanged. Up to eight retained rows per head may have extra copies after decompression. For an original logit s and count m, m identical pairs give total mass m exp(s). The evaluation uses actual repeated rows with an ordinary causal continuation. No bias, model or extra position transform is needed in materialization.

For each head, normalize the fit queries' causal attention against the full prefix. If p is that probability matrix, y = pV, and x is the vector of integer retained counts extended with zeros for dropped rows, minimize

    ||p x - 1||² + ||p diag(x) V - y||² / mean_q ||y_q||².

Each coordinate has a quadratic objective. Take the best positive integer improvement on a previously unused row, up to 32 copies, stopping at eight coordinates or when the cache reaches the original length. Exclude the four sinks and 64 forced tail rows from extra copies. Store eight little-endian uint16 pairs per head, each indicating the retained-row index and additional copies. A padding pair has zero copies. The 32-byte table is measured directly. Cache-wide headers and torch serialization are outside this isolated benchmark. An extra ordinary row costs about 35.6 bytes on average in P08's 8B control. Its marginal cost here is unknown.

Run in the local contest environment from the repo root, using the already cached P11 model revision.

    OMP_NUM_THREADS=1 python -m pytest -q kvhack/notes/p12
    HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 python -u kvhack/notes/p12/multiplicity.py

Use Qwen3-0.6B in float32 with P11's synthetic document seeds 11, 12 and 13. Each prefix is evaluated with the first six held lookup lines, indices 4, 9, 14, 19, 24 and 29. The compressor sees only 64 causal prefix queries per query head and no lookup lines. Compare full, fixed 10% selection, one more retained slot and sparse counts on the same teacher queries. Sum attention output SSE and log-normalizer SSE over all held lines. Stop unless copies save at least 10% of pooled output SSE over simple eviction, beat one extra slot on output SSE and do not increase pooled log-normalizer SSE over eviction. The pre-registered target concerns attention statistics on a smaller model. There is no generation, quantization or official score.

## CPU result

Commit 4c5031a, 4 tests passed. All three documents finished, with six independent held lookup lines each, 224 KV heads per document. The 7,168-byte count table per document expanded 158,592 retained rows across the three documents by another 102,180. Longest document took 43.00 seconds on CPU. See the [full experiment record](https://github.com/Smallfu666/compress-loop/issues/105).

| Method | Held output SSE | Held log-normalizer SSE |
|---|---:|---:|
| Drop | 2,299,842.96 | 44,376.72 |
| One more ordinary row per head | 2,290,722.63 | 44,291.52 |
| Sparse copies | 2,539,885.55 | 32,084.22 |

The count table reduced log-normalizer SSE by 27.70% but increased output SSE by 10.44%. It lost on output to both controls on all three documents. One possibility is that retained values poorly represent the lost ones on new queries. This run did not isolate why. Stop this variant.
