# r3b single-public-prefix fidelity smoke protocol

## Authority and frozen intent

This is a **runtime-fidelity calibration test**, not an algorithm-quality/P95/ratio verification and not the four-fit/eight-kill direction gate. It follows the independent review at commit `18b3c3b` and the clarified replay convention. No new allocation step/model/predictor is fit here; no official Dev/MRCR data is accessed; no submission candidate is created by virtue of a passing smoke.

## Inputs and controller-owned changes

The current reviewed changes add a dedicated `--stage smoke`, mandatory external asset SHA, device-consistent buffers, real position IDs and replay audit, an actual parent-parameter assertion, a synthetic full-parent roundtrip including the KL-path V, a single prefix scorer with actual kvh masking instrumentation, and an on-disk safe-reloaded K-only archive. The full capture/run path remains separately gated by four fit and eight disjoint kill captures. Side diagnostic two-kind decoding is not included in K-only payload accounting or the metric decision.

- Public Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`, TF `5.19.0`, an importable CUDA torch and pyarrow, one usable H200.
- Public WikiText train revision `b08601e04326c79dfdd32d625aee71d232d685c3`, file `wikitext-103-raw-v1/train-00000-of-00002.parquet`, SHA `74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212`. Controller independently downloaded and recomputed this exact SHA at 2026-12-12.
- Public freshly fitted plain parent/KVzap assets (`unit=head`, int8 basis `[36,2,8,128,128]`, `var=[36,2,8,128]`, no ctx predictor): **14,749,134 bytes**, SHA `3164217bd61745a264b4fbf2ec7f3154cc777c75942e2a3eb6fe7751845dca24`. CPU `weights_only=True` reload verified. This is not the official #663 asset hash `430f98269e46` and is not claimed as the original #758 artifact.
- Runtime: `/work/$USER/.../venv/bin/python` previously used by this owner's shared jobs, independently import-tested with torch `2.14.1+cu130`, Transformers `5.19.0`, pyarrow `26.0.1`. Reuse its installed packages read-only; do not edit that environment. A missing expected asset/data hash, interpreter bug or environment precondition is not an algorithm result.
- Keep 0.20, steps K1.6/V1.5, tail .5, head basis, KVzap, **pred=0, pack2=0**, no coarse-tier/norm/shrink/multiplier extras. Stage asserts these values on the real compressor.

## Frozen required live assertions

1. Exactly one 4,096-token prefix and 128-token public continuation, with the input token/data/model hashes specified above; no additional calibration captures and no threshold tuning from its outputs.
2. Environment -> harness registration before model construction; `eval()`; runtime imports including pyarrow and TF exactly 5.19; a real usable CUDA allocation. External expected asset SHA is supplied before the model or v10 constructor ever selects a file.
3. Raw-cache shape `[1,8,4096,128]` for all 36 layers; parent actual selection and machine-valid sink/head counts; normalized float32 encoder coefficients, not a rescaled fp16 encoder substitute. Reconstruction uses the archived fp16 mu/s convention and parent-decoded V.
4. Direct reconstructed K and validity-mask equality with genuine `v10.decompress`, for each layer. Independently require `rebuild_v(cap)` to equal the genuine parent's V on the same device/precision. Run a separate diagnostic two-kind A archive through the real v10 decoder as well; it adds no model invocation.
5. Obtain actual K-only `torch.save` bytes including rANS tables, escapes, frequency/padding/state and step metadata; write to disk, require the file length to match the measured dictionary serialization, reload with `weights_only=True`, and validate real tcoder roundtrip, group/table count and nonzero stream arity. No H0 or keep-0.2 scaling substitute.
6. Refit nothing. Compute one reference replay scoring pass and reuse that exact tensor for Arm A. The replay convention is
   `input = [prefix_last, cont0, ..., cont126]`, `position = 4096..4223`, `target = cont0..cont127`.
   Record all three ID sequences. It is not a claim of strict factorized raw-WikiText NLL; it is the preregistered continuation-of-cache replay metric.
7. Instrument the actual kvh forward (without changing its call into the original function) for every one of `36*128` compressed steps. The actual prefix validity structure must be consulted and expanded for the expected GQA ratio (32 query heads / 8 KV heads), with valid boolean mask shape and prefix/current sequence accounting. Do not rely only on a source inspection or model without masks.
8. Return finite log-probability rows with probability sums approximately one, and a finite per-position KL vector of exactly 128 elements. Record reference/compressed KL latency to re-estimate later fit/KILL cost. Timing or one-prefix KL does not establish quality, P95, an end-to-end compression ratio, 100x or a submission candidate.

## Expected resources and stop conditions

Approximation, **not a measured bill**: a generic setup allowance (60s) + prefill (3s) + parent compression (10s) + one Arm-A encode/decode/archive sanity (3s) + reference/compressed continuation scoring (2*5s), around 83s (~1.4 SU). Keep a time cap of **3 minutes, at most 3 allocated SU** for setup overhead and actual runtime uncertainty. The existing environment removes new-install cost; don't download model weights gratuitously or repeat imports. There will be **one** H200 fidelity job, measured from sacct, not a silently increased budget.

A mismatch on raw-parent versus A's bit-identical K/V/mask, archive/file count/dtype, token positions, nonzero rANS state/layout or actual mask usage is an **instrument-fidelity failure**, requiring a precisely named source fix before any further run. Missing interpreter/data, OOM, timeout or an unexpected host metaclass gets a separate infrastructure classification. None is an algorithm verdict and no failed prefix is used as a positive gate.

Only after all of these assertions pass may the controller review the actual timing and authorize the previously frozen four-fit/eight-kill plain-K matched-byte public continuation gate. This smoke alone never justifies fitting the 758-style context parent, accessing official Dev/test as a new held-out set, calling a stage Pareto improvement, or providing an official submission artifact.

## First live failure and bounded repair (pre-replacement-review)

Job `1021539` on 2026-12-12 used 34 allocated seconds / 0.5667 SU. Model loading and the genuine parent compression/decompression completed far enough to reach `freeze_capture_from_parent`. Before any fresh-prefix serialization or complete check, the new `extract_parent_v` call compared a CPU-side valid-count tensor with a CUDA-side `counts[l]` and raised a same-device `RuntimeError`. It produced no full prefix fidelity result or quality verdict.

The feared failure was reproduced independently in the saved job log. The controller repaired only the comparator's count device (`counts[l].to(per_head.device)`), not any raw V, array indices, selection, quantization, or measurement threshold. A regression verifies the explicit device migration at the comparison boundary while retaining the real parent decoder and exact extracted V content. Counts are integer presence evidence, so `.to(capture.device)` is not a dtype/value conversion. No broader retry or algorithm change is intended just by making this patch. The resulting crisp commit requires separately bounded review for a single replacement: previous single-shot authorization remains exhausted by job `1021539`; there is no inherent unlimited retry allowance. No full FIT/KILL gate, parent/context fit or official submission is authorized by this incident.

## Second capture boundary failure and required evidence

Replacement `1021759`, at exact earlier source `38d764f…`, consumed 33 s / 0.55 SU. It passed the preceding count comparison and reached `X_sel` construction, but CUDA-derived `head/rows` from the parent mask were then used to index CPU normalized X. Python raised `indices should be either on cpu or on the same device as the indexed tensor (cpu)`, before archive production or continuation KL. It is another instrument/data-layout failure, not an algorithm rejection or a P/ratio result.

The source change restricted to this incident is only `.cpu()` on the already-decoded parent mask before its masked indices are taken. Mask bits, Boolean dtype, original selection, layout and ordering are unchanged. It does not modify quantization, the split, fit/KILL choices, replay positions, H/B steps, archive definitions or pass criteria; nor does it imply permanently CPU-only execution once captures are loaded onto the intended working device.

A deliberately failing regression was added before that patch. It preserves the actual packed parent archive and instruments `_decode_mask2`'s returned boolean mask using native Tensor semantics. The regression requires migration before a guarded `nonzero`, rather than accepting the already-present terminal `mask.cpu()`. It independently checks decoded mask bits and dtype, derived head/row/count identity and order, parent-decoded V, and the complete rebuilt V against genuine v10 decode. The lambda/shared test state is isolated to that regression and does not change any production codec or quantizer state.

The exact corrected commit, source hashes and **16 arms + 17 driver = 33 total tests, 32 passed plus one explicit local runtime-registration skip** are required before the sole further bounded attempt. Any new failure still stops this line for review and decision; there is no implicit further retry and no claim of a qualified final codec from setup checks.
