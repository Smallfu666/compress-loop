# P14 · Whole-model transfer of repeated summary rows

Issue #107. CPU diagnostic with the local P11 and P13 model and fixtures. P11 measured attention statistics with fixed teacher queries. This check physically expands each FP16 summary into the missing cache rows and runs the model with that cache. No special attention bias. Keep the original position IDs for both the full-length reconstructions and shorter controls. Reset the cache between lookup lines.

The fixed arms are full, 10% drop, 15 additional ordinary rows, mean summary, and replay-fitted summary. The extra 15 rows are an estimate using the price of a retained row in P08. Here the selected vectors are unquantized. A summary is one FP16 key and value per KV head. The original length and number of retained rows determine its multiplicity.

Use 112 synthetic records per prefix and seeds 31, 32, 33. For each prefix, only the eight 16-token proxy slices enter the summary fit. Score lookup lines 4, 9, 14, 19, 24 and 29 independently. The first lookup token provides the prompt for predicting the second. Teacher forcing supplies the rest of each line. Report teacher-to-student KL in nats/token, top-1 agreement with the full model and target negative log likelihood (NLL) per continuation token. Sum all token statistics before division. A passing summary must reduce pooled KL by at least 10% against drop and beat the extra-15 control, improve KL on every document against drop, and avoid higher pooled NLL than drop.

    OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m pytest -q kvhack/notes/p14
    OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -u kvhack/notes/p14/transfer.py

There is no contest P or archive measurement in this experiment. Greedy decoding, real KVzap masks and actual 8B quantization remain separate checks.
