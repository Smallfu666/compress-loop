# v8_credit: max versus total reconstruction credit

Status: mathematical CPU validation only. No GPU job, dev-quality result, ratio result or adoption claim.

## Question and single factor

`v5.recon_scores` retains the maximum attention probability assigned to a cache token over replay queries and GQA
heads, then over replay chunks. This may overvalue a token with one unusually large attention event and undervalue
tokens used broadly across the context reconstruction. Broad tasks such as cwe/fwe might prefer total credit, but
repeated generic queries may instead make the sum worse.

`solutions/v8_credit.py` is v5 plus one switch:

- `KVH_RECON_AGG=max` (default): the original v5 formula and byte stream;
- `KVH_RECON_AGG=sum`: exponentiate each replay log-probability, sum over queries and GQA heads, then add that
  credit across replay chunks.

No other setting changes. Both modes use the same full-cache denominator, replay prompts, QSUB/chunk boundaries,
selection/tier code and quantizer. No replay pass or model call is added to decompression. The kept total per layer
is fixed, but the sum can redistribute it among heads, so a different packed sequence length is expected rather
than a count bug.

Implementation commit: `f88f7cc`.

## CPU evidence (2026-12-11; no dev items)

Command:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 uv run --frozen python -m unittest discover -s kvhack/tests -v
```

Result: 40 tests passed in 6.729 s, including the previous 36 and four new tests:

1. default `max` reproduces v5 bytes exactly;
2. both aggregations match the model's own attention probabilities across four replay chunks (absolute error below
   0.02 and error relative to each reference's global maximum below 0.001);
3. `sum` roundtrips have finite tensors and preserve the total retained count per layer, without assuming matching
   per-head counts or sequence lengths;
4. an unsupported aggregate is rejected.

The reference uses `output_attentions=True`; candidate hook cleanup is checked before that reference installs its
own framework capture hooks. This avoids mistaking reference instrumentation for a candidate hook leak.

These numbers are tensor-contract tolerances on a small random CPU model, not P, ratio, noise floor or quality
evidence. No valuable factual conclusion about downstream tasks is available yet.

## Risks and next gates

- Total credit can favor generic tokens visited by every replay query and may hurt exact needle retrieval. This is
  the central quality risk, not a passing test.
- Summing float32 probabilities allocates and reduces more intermediate data than the max path. Actual H200 time and
  memory need measurement later; no 5090 statement can be made.
- The two modes will be compared at one preregistered stress keep with paired identities, not swept at easy keeps.
  A below-+2 directional result is null under the shared rules; no aggregate parameter search is planned.

An independent Voldemort (DeepSeek) review of `f88f7cc` is running. No GPU will be sent by this lead before that
review, a separate smoke prereg, and an explicit restart after B1's two environment-instrument failures. Any future
run must first resolve the pinned public dataset with `snapshot_download`, set `KVH_DATA`, and verify every requested
parquet exists. B1's failure logs are not reused as evidence for or against this direction.
