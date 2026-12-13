# r3b controller-controlled checkpoint after model transport timeout

## Source provenance and ownership

- Parent source continued `508343a` and the GLM proposer's interrupted, uncommitted fidelity/runtime draft.
- The controller preserved that exact draft first as `r3b_transport_snapshot.patch`, SHA256
  `5ab1c29300f499927912f85f452ad8b3d9683f60505dabf9386e9505eca1e398`, then applied it in this separate controlled worktree. The original dirty proposer worktree was not reset or edited by the controller.
- One controller change followed the red test: the source-order assertion was changed to inspect actual AST call ordering, rather than `src.index('from_pretrained')` (which matched a docstring before the real call). The current implementation's actual order is protocol env -> import harness (register kvh) -> model construction.
- Only the four r3b solution/test files plus this note are included. The parent's `v10.py`, shared harness/tools/tests, main and other workers' paths were not modified.

## Independently executed checks

- `13` arms tests pass, including `test_arm_a_reproduces_real_parent_compress_decompress`:
  - construct a genuine parent `v10.KVCompressor`;
  - compress raw synthetic cache through the genuine `compress`;
  - capture the normalized float32 encoder inputs and actual parent-decoded V;
  - encode/decode Arm A through the frozen schema;
  - compare K, V and validity masks bit-exactly to genuine `v10.decompress`.
- `10` driver tests pass, including data hash, real asset binding, failure states, JSON/capture path hashes, first payload violation, shared reference log-probabilities and the AST startup-order test.
- `1` registration test is **skipped locally** because the selected CPU environment lacks `transformers`/`pyarrow`. It is not counted as an executed real registration check. The H200 environment must independently prove the real import/registration, model build, public prefix capture, and KL/cache-mask semantics.
- Shared tool secrets/leak scan is clean.

## What is now verified about the capture

The schema distinguishes normalized float32 K coefficients *before KLT* (encoder input), archival fp16 mu/s used to reconstruct, parent-decoded bf16 V, and a raw diagnostic K field. `freeze_capture_from_parent` recomputes the float32 normalisation with v10's own ops over all non-sink rows and on the same device. It does not take the archival fp16 constants as the encoder mean/RMS and does not quantize those normalized rows to bf16. Arbitrary per-head/per-column steps are subsequently coding/grid parameters, not implicit changes to selector or V.

The previous `508343a` readiness claim still needed this end-to-end regression; it is not retroactively treated as evidence that actual model prefill callback wiring/GPU partitioning already reproduced the raw parent compression.

## Frozen next gate, before any 12-capture budget

One **single public-prefix H200 fidelity smoke**, not a benchmark P, ratio or 100x evaluation:

1. Check actual `torch`, `transformers==5.19.0`, `pyarrow` imports and a CUDA context before model loading, using a job-managed environment and no serving assumption.
2. Bind an explicit public-calibration parent asset path and verify its SHA256 before constructing the parent. Do not silently fall back to a default file. Use the pinned public WikiText shard hash and public model revision.
3. Make the exact parent selection, retention positions, fp16 mu/s, actual parent decoded V and schema-2 float32 normalized K inputs on one raw prefix. Compare the raw-parent K/V/sinks/mask and A reconstructed K/V/validity with the genuine v10 path at the same working precision/device, then check real raw-K torch.save bytes (coder/tables/etc.).
4. Verify one small reference/A compressed continuation scoring path with the real `kvh` masking and 128-token teacher-forced continuation. Establish timing of this one prefix to estimate subsequent FIT/KILL cost. Reject non-finite or semantically inconsistent results as instrument failures, not codec quality results.
5. If a field differs, stop with exact device/dtype/index proof. Do not waive mismatch as numerical tolerance or tune an allocation parameter on that prefix. Reuse follows the fixed four FIT/eight KILL public split; any smoke prefix is calibration setup, not a fresh segment added to the quality evidence.

Only after a passing fidelity smoke should the controller run the pre-registered four FIT/eight KILL plain-K A/H/B matched-payload gate. The current `--stage plan` estimate is **564 seconds = 9.4 SU** under explicit conservative assumptions, not a measured cost or a universal 10-SU-per-idea allowance. Re-estimate from actual timings. No direct official Dev/MRCR access by proposers, no P95 claim, no submission, no parent/context integration until both gates are passed.

## Current boundary

This checkpoint does not create a qualified candidate. The prior all-row 0.689/0.716 numbers remain analysis-only; the incorrect keep-0.2 extrapolation is withdrawn. No GPU-SU has been spent on r3b. The official team reference remains the previously verified teammate submission #758 (P97.824839843, rounded 71.61x); no local re-fit is called its original official artifact.
