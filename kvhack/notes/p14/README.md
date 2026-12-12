# P14 · Whole-model transfer of repeated summary rows

Issue #107. CPU diagnostic with the local P11 and P13 model and fixtures. P11 measured attention statistics with fixed teacher queries. This check physically expands each FP16 summary into the missing cache rows and runs the model with that cache. No special attention bias. Keep the original position IDs for both the full-length reconstructions and shorter controls. Reset the cache between lookup lines.

The fixed arms are full, 10% drop, 15 additional ordinary rows, mean summary, and replay-fitted summary. The extra 15 rows are an estimate using the price of a retained row in P08. Here the selected vectors are unquantized. A summary is one FP16 key and value per KV head. The original length and number of retained rows determine its multiplicity.

Use 112 synthetic records per prefix and seeds 31, 32, 33. For each prefix, only the eight 16-token proxy slices enter the summary fit. Score lookup lines 4, 9, 14, 19, 24 and 29 independently. The first lookup token provides the prompt for predicting the second. Teacher forcing supplies the rest of each line. Report teacher-to-student KL in nats/token, top-1 agreement with the full model and target negative log likelihood (NLL) per continuation token. Sum all token statistics before division. A passing summary must reduce pooled KL by at least 10% against drop and beat the extra-15 control, improve KL on every document against drop, and avoid higher pooled NLL than drop.

    OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m pytest -q kvhack/notes/p14
    OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -u kvhack/notes/p14/transfer.py

There is no contest P or archive measurement in this experiment. Greedy decoding, real KVzap masks and actual 8B quantization remain separate checks.

## Result at 1ce9c7b

All three tests passed. The three documents had 4,498, 4,485 and 4,536 prefix tokens. Across 18 independent lookup continuations, 384 next-token predictions were scored. Wall time was 174.08 s including load, with 62.58 s for the slowest document over all five arms. The [experiment record](https://github.com/Smallfu666/compress-loop/issues/107) includes the settings and interpretation.

| Arm | KL (nats/token) | Top-1 agreement | NLL (nats/token) |
|---|---:|---:|---:|
| Full | 0 | 100% | 2.32297 |
| Drop | 1.06719 | 62.50% | 3.42436 |
| Extra 15 | 1.05523 | 61.98% | 3.42022 |
| Mean | 1.08063 | 63.54% | 3.48126 |
| Replay | 1.16349 | 50.26% | 3.55777 |

Neither summary passed. Compared with drop, mean KL rose by 1.26% (worse on all three documents), and replay KL rose by 9.02% (worse on two of three). Both increased pooled NLL. Errors in later queries may accumulate when the model consumes the reconstructed cache. Differences in lengths and documents from the earlier attention diagnostic also matter. This experiment cannot separate those explanations.
