# 240 bytes per token pilot · [#262](https://github.com/Smallfu666/compress-loop/issues/262)

This offline extension to [#257](../latent_residual/README.md) uses the same frozen P82 pair. It has no access to the question during compression. Every position is retained. The first BF16 KV is exact.

The first 8,192 WikiText-2 train tokens define a shrunken dictionary of 64 features per low-16-bit token class. The next 8,192 fit ridge regression on the current class and lags 1, 2, 4 and 8. A current-token mean cancels out of all within-token Haar differences. Preceding tokens can differ. The diagnostic measures the fraction of detail energy left after this prediction on a fourth window.

The third 8,192 tokens fit 256-centroid product quantizers on the transformed residuals. Each row gets 96 K indices, 32 V indices and two FP16 scales. V is conditioned on reconstructed K. The decoder restores the predicted coordinates and accounts for the K contribution already included in the V predictor.

After decoding the main packet, the encoder projects the remaining error into the frozen 384 side coordinates. Each position gets one to four leading groups of 96 two-bit coefficients. Extra groups go to the largest remaining squared tails in projected space. This criterion ignores quantization and attention sensitivity. The packet includes the two-bit group counts, value tables, permutation, group sizes, class labels and sink. Below 2,106 positions the minimum allocation can exceed 240 bytes per token.

## Reproduction

Use the pinned model, data and environment from [#239](../context_ar2/README.md) and the external `AR_P82` directory from [#257](../latent_residual/README.md). Only the 4096 RULER parquet and WikiText-2 train parquet are needed. Use a fresh output path.

```sh
export PYTHONPATH=kvhack KVH_AGNOSTIC=1 KVH_MASKMODE=normal HF_HUB_OFFLINE=1
unset KVH_SDPA KVH_PCA_ASSETS
export AR_OUT="$PWD/out/diagnostic"
mkdir -p out
python -u -m notes.lag_pq.run
env -u AR_MODEL -u KVH_DATA python -u -m notes.lag_pq.run --decode
```

The second process reads the saved packet and fixed assets and compares the reconstructed BF16 cache hash. The diagnostic uses WikiText-2 tokens 24,576–28,671. The paired quality test uses the unchanged harness and identity on 13 previously used 4K RULER items (seed `kvh`, skip 8). Report aggregate serialized bytes and P, the actual-length subset, and the cost of counting both fixed files once. The pilot cannot establish generalization.
