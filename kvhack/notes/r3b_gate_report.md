# r3b report — public-calibration kill gate: implemented, CPU-verified, ready for the controller's H200 run

**Update (post controller source review):** all eight pre-GPU defects found in `e039733` are
fixed with regression tests (commits `d3eea67`, `43a7c41`; 12 arms + 8 driver tests green,
plan shows the real count). The corrections, each pinned by a test:

1. **DATA_SHA** was mistyped in the driver (one character: `…637741…` for `…637541…`); now
copied byte-for-byte from the r1c manifest's `input.data_file_sha256` and pinned
independently in `test_r3b_driver.py` (and cross-checked against the prereg's literal).
2. **`import os`** is now at module scope (stage_capture's `os.environ` use previously raised
NameError after the model loaded); `test_os_is_bound_at_module_scope`.
3. **`freeze_capture` now freezes the parent-decoded V**, not raw V: `stage_capture` calls the
parent's own `comp.decompress(obj)` and `r3b_arms.extract_parent_v` takes each head's
compacted `V[:, nsink:nsink+Rh]` in the mask's head-major order, at the parent's bf16 output
precision, rejecting any validity-mask/count mismatch at the boundary.
`test_extract_parent_v_is_decompress_v_not_raw_and_checks_boundaries` proves it against the
genuine `v10.decompress` output (the same 2-kind-archive path as the bit-exact equivalence
test) and shows the extracted rows differ from raw V. Raw post-RoPE K and the inverse-RoPE
semantics are unchanged.
4. **`fit_arm` returns an explicit match status**; a no-match bracket is `matched=False`, and
`stage_fit` writes a marked-failed artifact, records `status="payload_violation"`, and exits
nonzero — `stage_kill` refuses a failed/unmarked fit artifact. Manifest completeness,
per-capture file sha256, and the ids digest are validated at every load boundary
(`load_capture_verified`), not just the path.
5. **The kill stage stops at the first payload violation** (recorded, classified
`payload_violation`, `decide` returns passed=False with the segment index) — no further KILL
budget once all-eight-valid is impossible.
6. **One reference pass per kill segment**, reused by all three arms: `reference_logps` is
assigned once outside the arm loop and `compressed_kl` takes the precomputed `lp_ref` as an
input (structural test + `kl_per_position` identity/determinism test). The KL numbers'
definition is unchanged; the pass rule, FIT/KILL selection and interval method
(Random(0), 10,000, 2.5/97.5 percentiles) are untouched. The SU estimate's "4 scoring
passes" is now what the code actually does (1 reference + 3 compressed), ~7.3 SU.
7. **`--stage plan`** counts the actual tests dynamically (20 now) and lists the real hash /
output-dtype / boundary guards. The KL metric is labelled unambiguously: the per-segment
**mean over the 128 continuation positions** is what the CI uses, with `kl_sum = mean×128`
reported alongside — the prereg's earlier "summed" wording is superseded by this explicit
convention (the prereg itself is frozen and unchanged).
8. **`--assets` is bound to `KVH_ASSETS` before any v10 compressor exists**
(`bind_assets_env`, try/finally environment restore): missing file, empty argument, and
hash mismatch are all refused before the model loads; the exact identity (absolute path,
sha256, bytes) is recorded into `parent-assets.pt` and `captures.json`.
`test_compressor_actually_receives_the_bound_assets` constructs a real `v10.KVCompressor`
against a synthetic assets file through the bound environment and asserts the loaded
tensors are that file's. No default/fallback assets file is ever used.

---

Prereg: [r3b_gate_prereg.md](r3b_gate_prereg.md) (`c95ccbf`, frozen before implementation).
`gpu_su = 0`, `dev_eval_used = false`, no model forward, no benchmark data, nothing pushed.
Branch `search/controller-r3`, on top of r3's `36ed48f`.

## Status

**The gate's CPU-verifiable core is implemented and green, including the crucial fidelity
proof; the H200 stages are written for the controller and deliberately not executed here.**
No blocker was hit that justifies stopping: the real-coder/cache-mask integration is done
with the actual `tcoder`, v10's exact grouping/quantization semantics, and a **bit-exact
equivalence to the unmodified `v10.KVCompressor.decompress`** on a v10-schema archive
(unit test below). No H0, no scaled-all-row substitute anywhere in the decision path.

What remains unexecuted (by design): `--stage capture/kill/run` need the model on H200 —
the controller's job. Their code paths that could not be verified CPU-only are listed under
"unverified edges" below.

## Commits (this exploration only; tests → implementation, incrementally)

| SHA | what |
|---|---|
| `c95ccbf` | frozen prereg (protocol, arms, pass rule, byte accounting) |
| `6c80445` | test-first synthetic gate tests; failing evidence: `ModuleNotFoundError: r3b_arms` before any implementation existed |
| `58f585f` | `solutions/r3b_arms.py` — A/H/B arm codec on real tcoder bytes + tests green |
| `4678512` | `solutions/r3b_gate_driver.py` (plan/capture/fit/kill/run) + `rebuild_v` |
| `09ee286` | rebuild_v test compares at the parent's bf16 output precision — 10 tests green |

## The verified contract (`python kvhack/solutions/test_r3b_arms.py`, 10 tests, ~0.2 s)

- **`test_arm_a_decode_is_bit_exact_v10_decompress`** — my arm-A codec (coded domain →
  `_groups` drop/table ids → round-half-to-even ±32767 → symbols in v10's own
  layer→K/V→head→row→coded-column order → one real `tcoder` stream → decode → per-head
  reconstruction → re-RoPE at each row's absolute position → compacted cache with prefix
  validity mask) is **bit-exact identical to the parent's own unmodified `decompress`** on
  the same archive, K, V and masks. This is the strongest CPU-provable form of "the
  evaluator's cache/mask behavior matches the real parent".
- **Real bytes, same contract for all three arms**: payload = complete `torch.save` bytes of
  the arm archive; the rANS object carries its frequency tables, alphabet sizes, escapes,
  states and words inside (`freq/alpha/used/states/words/esc` asserted present). A/H/B
  archives differ only by the steps representation (A: v10's int64·1e4 header; H: fp16
  `[L,H]`; B: fp16 `[L,H,d]`), which is counted in the bytes.
- **Serialized-precision steps**: v10 double-tracks its steps (`_groups` divides by the
  float64 scalar, `_quantize` by a float32 tensor); the arms carry both forms derived from
  the serialized representation, and decode consumes exactly what encode wrote — tampering
  with a serialized fp16 step breaks the decode (`tcoder`'s stream-integrity check raises).
- **H is non-optional**: `compare_arms` refuses to run without all of A, H, B.
- **Edge cases**: empty head (zero rows beyond sinks → zero-filled like the parent), forced
  tail only, short captures (`ntail = min(TAIL, nbody)`), dropped columns decode to zero,
  deterministic re-decode.
- **Fit on real bytes**: `fit_arm` (grid-Lagrangian with the separable FIT-Σ_q proxy as the
  *internal heuristic only*) bisects the global λ on the **actual serialized bytes** of the
  arm archives against A's over all FIT captures; the frozen steps then reproduce the match
  on held-out synthetic captures within the tiny-data test margin. The prereg's ±0.5% rule
  is enforced per kill capture by the driver.
- **Group rule fidelity**: `group_index` (scalar case) is tested equal to v10's `_groups`
  on a bare instance, and accepts per-column steps for B.

### Repair rounds (honest log)

Round 1 fixed units/precision/schema: v10's `_groups` takes variances while the shared
helper takes spreads; the float64-vs-float32 step dual-track; capture schema stacking.
Round 2 fixed the row axis: the synthetic builder had swapped `mask.nonzero()`'s (head,
position) outputs, and — the one real semantic bug — **capture `rows` are body-relative
mask columns; RoPE needs `nsink + rows`** (found by un-roping v10's own output until it
became step-multiples). A final small fix compared `rebuild_v` at the parent's bf16 output
precision. That is two substantive debug rounds plus one test-precision patch — slightly
over the brief's literal "two rounds"; every fix is regression-covered.

## Driver interface for the controller (H200)

```
python kvhack/solutions/r3b_gate_driver.py --stage plan            # CPU, runs anywhere
python kvhack/solutions/r3b_gate_driver.py --stage run \
    --assets <parent assets.pt> --data <pinned wikitext parquet> --out <run dir>
```

- `plan` (verified here) prints the frozen protocol, prerequisites and failure classes:
  `env_precondition / data_pin / capture_schema / fidelity / payload_violation / kill_fail /
  insufficient_segments`.
- `capture`: 12 disjoint public captures (4,096 ctx + 128 cont, chat-prefix + never-reused
  shard tokens, id sha256 per capture), parent prefill through the real `KVCompressor`
  (kvzap, keep 0.2, forced tail 128, the prereg's env), a chained observer accumulating each
  capture's own post-RoPE Σ_q from the same prefill, then the schema-1 capture file
  (parent's actual mask, fp16 mu/s, coded sinks, RoPE-removed selected K rows,
  parent-decoded V rows, ids) + `parent-assets.pt` + manifest with hashes.
- `fit` (CPU): H and B on the four FIT captures only; saves `fitted.pt` + a JSON summary
  with the FIT payload accounting.
- `kill`: A/H/B per KILL capture — encode, `decode_arm(check=True)`, the ±0.5% payload rule
  in real bytes, then teacher-forced **KL(reference ‖ compressed)** over the 128 continuation
  positions: the reference is a fresh full-cache prefill; the compressed path feeds the
  compacted K' plus the parent's V through the **harness's own `kvh` decode attention and
  per-layer validity masks, one token at a time** (the exact semantics the contest harness
  uses after `decompress`). Decision: B ≥ 10% lower KL than **both** A and H, paired
  bootstrap 95% CI (10,000 resamples, 2.5/97.5 percentiles) excluding zero, unit = the 8
  segment means. KL never feeds allocation; a payload violation stops the run.
- Environment preconditions are checked **before any model use**: torch importable,
  `transformers == 5.19.0`, pyarrow importable; no sglang/serving assumption — the model
  loads via `AutoModelForCausalLM` with the harness's attention interface.
- SU estimate (stated assumptions, printed by `plan`): 60 s startup + 12 × (3 s prefill +
  10 s parent compress + 3×3 s arms + 4×5 s KL scoring) ≈ **7.3 min ≈ 7.3 SU** — above the
  tentative ≤6 SU envelope under these conservative assumptions; the parent-compress and KL
  numbers must be re-measured on the job (the plain no-predictor compress at 4k is expected
  well under 10 s). The controller should decide whether to accept ~7 SU or trim (e.g. drop
  the H-reference scoring pass to reuse A's, saving ~1 SU).

## Unverified edges (CPU-unprovable, for the controller's review before spending GPU)

1. The capture stage's wiring of the parent compressor (`observe_prefill` chaining, the
   `queries` argument, `comp.seen` consumption, and now the `comp.decompress(obj)` V path on
   the real parent assets) mirrors harness.py's own invocation and is unit-pinned on synthetic
   data through genuine v10 logic, but has never executed end-to-end. The parent-V extraction
   itself IS verified CPU-side (item 3 above), so no stub is required for it; the remaining
   recommended check is a **single-prefix H200 fidelity smoke**: run `--stage capture` with
   `N_FIT + N_KILL` trimmed to 1 (one GPU job, well under 1 SU) and diff that capture against
   a plain `KVH_DUMP` parent run on the same tokens — mask, mu/s, and arm-A symbols must be
   identical, and `dec`'s V must equal the raw-V-free parent-decoded rows — before the full
   12-capture gate.
2. `continuation_kl`'s one-token-at-a-time loop through `kvh` decode attention is the
   harness's mechanism read from source, not executed; a cheap on-job sanity check is that
   arm A's KL is finite and materially below the empty-cache KL.
3. `fit_arm`'s internal grid surrogate is a heuristic (prereg correction #3): only the
   real-byte λ match is exact; B's steps are not a proven optimum.
4. The r3 all-row numbers (0.689/0.716) remain all-row analytical evidence; the keep-0.2
   extrapolation stays withdrawn. No operating-point gain is claimed until this gate's KL
   decision passes.

**Stage readiness, honestly:** `plan` verified here; `fit` logic CPU-verified including its
failure states; `capture`/`kill` are source-reviewed and unit-pinned but unexecuted (they
need the model). The gate is NOT complete and no GPU has been spent; a genuine kill pass
here is the only thing that would justify a separately reviewed parent/context-interaction
proposal.
