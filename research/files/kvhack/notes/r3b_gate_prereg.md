# r3b prereg — frozen public-calibration kill gate (actual rows, true streams, continuation KL)

Written and committed **before** any gate implementation ran. Worktree
`$HOME/compress-loop-worktrees/autocache-r3`, branch `search/controller-r3`, on top of `36ed48f`
(r3 all-row analysis). Authority: `r3b_gate_brief.md`; independent review `375e0242…` returned
GO_WITH_FIXES limited to this gate.

## Carried-forward corrections (binding)

1. r3's 0.689/0.716 numbers are **all-row analytical evidence only**; the "scales by keep 0.2"
   extrapolation is withdrawn. This gate measures the actual selected-row operating point.
2. r3's "within-layer" factor mixed between-head heterogeneity. Arm **H** (one scalar step per
   (layer, KV head)) is a required control in every comparison; no attribution to coordinates
   until B beats H.
3. The fit-time per-column entropy search is a **surrogate**; B's steps are an optimized
   heuristic, not a proven optimum. Only the **actual serialized bytes** decide payload matches.
4. Payload = real `torch.save` bytes of the arm archive with the real `tcoder` rANS stream
   (frequency tables, escapes, states included in the object). No H0 anywhere in the accounting.
5. Actual parent selector masks, fitted basis/spreads and fp16 mu/s constants; no own top-k, no
   full-context predictor in A/H/B, no r3 `metric.pt` σq reuse for allocation (fit weights come
   from the FIT captures' own reference prefill queries).
6. The r3 exact distortion stays labelled a logit second-moment proxy; the gate's decision
   metric is continuation KL only.

## Frozen protocol

**Data.** 12 disjoint public WikiText-103 train captures (pinned revision
`b08601e04326c79dfdd32d625aee71d232d685c3`, file
`wikitext-103-raw-v1/train-00000-of-00002.parquet`, sha256
`74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212`): each = 4,096-token context
+ 128-token continuation, disjoint token blocks (only the tokenizer/chat prefix and the standard
one-token teacher-forcing replay are shared). The exact deterministic loader (seed, offsets,
chat template, `add_special_tokens=False`) is frozen in the driver; per-capture token-id hashes
are recorded. **FIT = captures 0–3, KILL = captures 4–11.** Public calibration only; never an
official held-out set; no benchmark questions/answers.

**Model / parent config (pinned).** Qwen/Qwen3-8B `b968826d9c46dd6066d109eabc6255188de91218`;
`keep=0.20`, `step_k=1.6`, `step_v=1.5`, `tailstep=0.5`, `KVH_RND=0.5`, kvzap scoring, head-unit
basis, no tiers/rownorm/shrink/norm, **no context predictor** in any arm. Parent assets
(basis/spreads/mult) pinned by sha256 in the run manifest; the capture records the parent's
actual per-(layer,head) selection, retained positions (ascending), fp16 mu/s, coded sinks, the
parent-decoded V rows, and the capture's own prefill Σ_q (r1c construction, post-RoPE queries,
GQA group sum, mean over tokens / d²).

**Arms** (fitted, if at all, only on FIT; identical mask, basis, mu/s, sinks, V):
- **A:** plain raw-K integer/order-0 at the operating point — v10's exact plain path: steps
  header `round(x·1e4)` int64, decode step `k/1e4`, tail `k·tail/1e8`; `_groups`
  spread-based column drop + half-octave table ids; round-half-to-even, ±32767 clamp; one
  `tcoder` stream over the K symbols in v10's own (layer → head → row-major coded columns)
  order with per-row-class groups; archive = `torch.save` of the v10-schema K object
  (rans + steps + mask + mu/s K + sinks).
- **H:** one fp16 step per (layer, KV head), body/tail ratio retained (global 0.5); same coder,
  same schema plus an `h_steps` fp16 tensor.
- **B:** one fp16 step per (layer, KV head, column); same coder, same schema plus a `b_steps`
  fp16 tensor. Encode and decode both consume the fp16-rounded step values (tested).

**Fitting (FIT only).** Grid-Lagrangian per-column search (40-point log-grid, realized rounding
error and per-column surrogate entropy on FIT selected rows; weights = FIT captures' own Σ_q,
position-rotated like r3 but on actual selected positions). One global λ per arm bisected so
the arm's **actual serialized FIT payload** (real bytes incl. its step table) matches A's
within ±0.5%. Then steps are frozen (sha256 in the manifest) and never re-fit. No KILL symbol,
KL, query, seed, layer, head or grid choice may use KILL data. Per-kill frequency tables are
computed inside each kill archive and fully counted in its bytes.

**Kill measurement.** Per KILL capture: fresh reference forward (full uncompressed cache) and
arm forwards (parent-selected rows; K = arm-decoded, V = parent-decoded, sinks parent-decoded;
cache rebuilt exactly like v10's decompress: compacted ascending rows, per-row-position RoPE,
zero-filled, prefix validity mask — equivalence to the real `v10.decompress` is proven
bit-exactly in unit tests on arm-A archives). Teacher-forced
**KL(reference ‖ compressed) summed over the 128 continuation positions**, every K layer
modified simultaneously, V unchanged. KL never feeds allocation.

**Payload rule.** Every A/H/B kill archive must be within **±0.5% of A's** bytes for the same
capture (fit-match does not waive kill matches).

**Pass (frozen).** B reduces pooled continuation KL by ≥ **10% vs BOTH A and H**, and a paired
95% CI for each improvement excludes zero. Statistical unit = the 8 segment-mean KLs (one mean
per kill capture; no pseudo-replication over tokens); interval method = paired bootstrap over
the 8 differences (10,000 resamples, percentile CI), reported with exact per-arm means,
paired differences, and all hash identities. Any payload violation, any failed fidelity check,
or a B failure on either comparison ⇒ **stop**; no benchmark tuning, no parent fitting, no
λ re-fitting. Analytical promise cannot override a kill failure.

## What is implemented now vs later

Now (CPU, this worktree): the frozen capture schema + validation, the A/H/B arm codec on real
`tcoder` bytes with real `torch.save` accounting, bit-exact decode, the compacted-cache
rebuild, the allocator with real-byte λ matching, the driver entry point (`--stage plan` runs
CPU-only; `capture`/`kill` stages are written for the controller's H200 job and are **not**
executed here), and synthetic unit tests including a bit-exact equivalence test against the
unmodified `v10.decompress` on a v10-schema archive. Later (controller, H200): model forwards,
captures, KL. `gpu_su=0`, `dev_eval_used=false` for everything in this worktree.

## Falsifier order

1. Unit tests (incl. v10 bit-exact equivalence, fp16 step identity, ragged/short captures,
   dropped columns, same-byte-contract across arms, H present in comparisons) — any failure
   blocks the gate.
2. If the real coder/cache-mask API cannot be made faithful (equivalence test unfixable within
   two repair rounds), report the minimal blocker and stop — no H0 or scaled-all-row substitute
   may be called a pass.
3. Controller H200 run: payload ±0.5% on all 12 captures, then the KL decision rule above.
