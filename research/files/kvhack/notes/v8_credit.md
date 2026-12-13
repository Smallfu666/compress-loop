# v8_credit: max versus total reconstruction credit

Status: mathematical CPU validation only. No GPU job, dev-quality result, ratio result or adoption claim.

## Question and single factor

`v5.recon_scores` retains the maximum attention probability assigned to a cache token over replay queries and GQA
heads, then over replay chunks. This may overvalue a token with one unusually large attention event and undervalue
tokens used broadly across the context reconstruction. Broad tasks such as cwe/fwe might prefer total credit, but
repeated generic queries may instead make the sum worse.

`solutions/v8_credit.py` is v5 plus one switch:

- `KVH_RECON_AGG=max` (default): the original v5 formula and byte stream;
- `KVH_RECON_AGG=sum`: exponentiate each actual reconstruction-body log-probability, sum over body queries and GQA
  heads with a log-space reduction, then add that credit across replay chunks. The fixed repeat instruction is not
  counted repeatedly per chunk.

No other setting changes. Both modes use the same full-cache denominator, replay prompts, QSUB/chunk boundaries,
selection/tier code and quantizer. No replay pass or model call is added to decompression. The kept total per layer
is fixed, but the sum can redistribute it among heads, so a different packed sequence length is expected rather
than a count bug.

Initial implementation: `f88f7cc`. Independent review returned NO-GO because it counted the fixed instruction
once per chunk and left multi-QSUB accumulation untested. Follow-up `db241a1` counts body rows only and explicitly
tests QSUB 3 versus 1024. A still stronger demand for identical kept sets across different replay chunk sizes was not
accepted: different chunk sizes change the replay query positions and causal history, so that is not a pure numerical
invariance test.

## CPU evidence (2026-12-11; no dev items)

Command:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 uv run --frozen python -m unittest discover -s kvhack/tests -v
```

Result after the follow-up: 41 tests passed in 6.842 s, including the previous 36 and five new tests:

1. default `max` reproduces v5 bytes exactly;
2. both aggregations match the model's own attention probabilities across four replay chunks (absolute error below
   0.02 and error relative to each reference's global maximum below 0.001);
3. `sum` roundtrips have finite tensors and preserve the total retained count per layer, without assuming matching
   per-head counts or sequence lengths;
4. total credit is numerically invariant to QSUB 3 versus 1024, exercising accumulation across query subbatches;
5. an unsupported aggregate is rejected.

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

The first independent review rejected `f88f7cc`. A second independent review of `db241a1` returned GO for a small
smoke: it verified that repeat instruction rows are excluded and multi-QSUB accumulation executes, and found no
correctness blocker in the formula. Residual caveats: the full-size float32 logsumexp may still cost as much memory as
its predecessor (no memory-fix claim), a cross-chunk mutant needs an explicit check before a future experiment, and
CPU numerics do not prove bf16 GPU behavior or fit 32 GB. Any GPU must use a new prereg, the supplied data resolution
preflight, and an execution/gate record; no official-quality inference is allowed. B2 is currently behind the
channel-mixed-bits and official/data-calibration work, not automatically approved for a full dev run.
