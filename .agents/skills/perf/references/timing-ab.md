# Timing A/B: frozen, interleaved, proven, checked

## 1. Freeze both sides before the first sample

Write into the prereg (`prereg.md` §1), committed before the run:

- **Full** base and candidate SHAs (40 hex), the clean diff, and the exact environment: interpreter and library
  versions, driver, accelerator, image digest.
- Workload revision; worker and thread counts; sizes, shapes and inputs; any environment variable that selects a code
  path. **Combining changes means one integration branch with its own SHA** — separate gains do not add.
- A **code-only A/B holds the setup fixed.** Searching each side's best settings answers a different question; if you
  do that, disclose every config per point and never call it one A/B.

## 2. Timing protocol

- At least two fresh runs per arm in `A B B A` order, every sample reported, not just the median. `tools/ab.py` runs
  the order and the arithmetic: `tools/ab.py --arm A=<cmd> --arm B=<cmd> --order abba --repeat 2` prints one row per
  sample, takes the noise `N = |A1−A2| / mean(A)` from the A/A pair, and passes an arm only when `G ≥ 3N`.
- Randomise and interleave per-shape samples across arms after warm-up, with a separate confirmation pass at the
  routing boundary. One small tensor reused in a loop flatters a microbenchmark: rotate the inputs or reproduce the
  real state.
- Both arms on the **same machine inside one session**: machines differ up to 4× under load and an idle `nvidia-smi`
  cannot see it. Derive the noise threshold from an A/A pair there, not from a borrowed "1 %".
- **Validity checks borrowed from MLPerf Inference's compliance tests** (`TEST01`, `TEST04`, `TEST06`, `TEST09`): an
  A/B is VOID unless (a) both arms do the same work — output count or size within 2 % (a speed-up from doing less is not a
  speed-up); (b) any cache state is the same in both arms, disabled or flushed per leg, and the report says which;
  (c) quality is checked at the size and batch the timed run used. Write these three into the prereg.

## 3. Prove the candidate ran (after timing, never instead of it)

A faster path the program never takes validates the fallback, not the change. After the unprofiled timing, take a
**short** trace or a dispatch counter for every phase the change claims; match shape, padding and output format. A
setting being on by default does not show the code ran. Keep **profiler-attributed timings and unprofiled numbers in
separate tables**; an attached profiler is a party to the measurement.

## 4. Correctness at the operator level

- Set tolerances from the operator's contract **before** looking at the candidate's errors.
- Integer outputs (indices, ids, metadata) compare exactly. For top-k compare the selected **set** and the dense
  weights; a slot permutation under ties is not a changed set.
- Cover zero batch, masked rows, padded rows, buffer reuse with changed input, and the fallback outside the fast path.
- Preserve the **rounding contract**, not just the formula: which product is rounded before an FMA, clamp order, where
  low-precision rounding happens, the quantisation group, and how scales are rounded and laid out — two algebraically
  equal expressions can differ near cancellation and then cross a quantisation step.
- **If you claim lossless, prove it bit-exact** on the real inputs: byte-identical outputs, or an exact-output audit
  per case. Otherwise say "not bitwise identical" and fall through to the quality check.

## 5. Reporting the result

- Report correctness, dispatch proof, task scores and profiler-free timing as four separate sections, never merged
  into one sentence (`claims.md`).
- **No gain is a result.** Write "no stable end-to-end gain on this workload" when that is what you measured; when one
  of many candidate families helps, keep only that one, remeasure it isolated, and do not reuse the combined numbers.
- Per-item cost = total ÷ items, counted once. Say which convention you used.

## Attribution

> The ideas here (frozen comparison, dispatch proof after timing, operator vs model evidence kept
> separate, paired accuracy transitions, simulated vs real speculative acceptance) come from
> BBuf/AI-Infra-Auto-Driven-SKILLS at `475af5a803db671c75d60a95c5a1c623024b466e`, path
> `skills/llm-serving-auto-benchmark/references/paired-validation.md`
> (https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/475af5a803db671c75d60a95c5a1c623024b466e/skills/llm-serving-auto-benchmark/references/paired-validation.md)
> and `skills/llm-torch-profiler-analysis/references/dsv41-kernel-optimization.md`, and from upstream PR
> bodies cited inline (BBuf's, except 34318 and 37018 by RunFMe, approved by BBuf). **That repo has no
> LICENSE file (GitHub reports no license).** No upstream text is copied. The section order follows
> `paired-validation.md`, and the wording is ours. For the full upstream reasoning, read that file in place in that
> repo at pin `371dee0` (2026-11-05; `paired-validation.md` changed one line since `475af5a`. Upstream rewrote its history:
> `475af5a` is now `5e9fa2d`, kept locally as the tag `old-history-475af5a`. The DSV4.1 reference was removed in
> `f4ad503`; read it at that tag). Adapted from one row of an earlier internal playbook (`b8adcba`); the
> cross-framework flag search in that row is not adopted here.
