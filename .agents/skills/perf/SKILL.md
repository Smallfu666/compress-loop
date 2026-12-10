---
name: perf
description: "Prove a change is faster without fooling yourself: ceiling, frozen arms, ABBA, noise, proof the path ran."
---

# Performance A/B for a code change

The metric is speed only when the task scores speed; on a size or quality task, a timing claim is not a result. Read
`task/TASK.md` first. This skill is the whole common path; `references/timing-ab.md` holds the rules with their
precedents.

**The bar.** A perf claim needs an end-to-end gain of at least **3× the measured run-to-run noise** (5% when noise is
not measured), with the arms interleaved. A microbenchmark alone never counts: it prices an op, not the run. A timing
without its machine, sizes and command is not a bar either — a bar without its setting is a rumour.

## Inputs

| Item | Why | How to get it |
|---|---|---|
| Base and candidate full SHAs, clean diff | the A/B compares exactly two trees | `git rev-parse`, one integration branch if changes are combined |
| The exact command, sizes and inputs | a comparison only holds under the same settings | the task's own entry point, or your earlier run in `notes/` |
| Thread, device and environment settings | they select the code path | the shell that runs it, printed by the arm |
| The ceiling | bounds the best possible gain | the arithmetic below, or a trace (`references/where-time-goes.md`) |

## Workflow

1. **Ceiling before any paid run.** Per-call saving × calls per step ÷ step time, or bytes ÷ bandwidth, citing the code
   or the trace. Below the bar → stop with a written negative (2026-11-18: an uncomputed ceiling wasted a whole lane).
   `.agents/skills/loop/SKILL.md` §2 owns the form of the `Ceiling:` line; do not restate it, write it.
2. **Freeze both sides** in the prereg (`.agents/skills/evidence/references/prereg.md` §1): SHAs, diff, interpreter and
   library versions, thread counts, sizes, inputs, and any environment variable that changes which path is selected.
   Hold the setup fixed; tuning each side's best settings is a different question.
3. **Smoke with the exact arm commands.** Print and assert every setting the arm relies on, and check your baseline
   against the reference one: off by more than ~20% → stop and reconcile. A self-written harness once read a baseline
   5× off the reference and concluded the opposite.
4. **Time it** with `tools/ab.py`:
   ```bash
   tools/ab.py --arm A="<command>" --arm B="<command>" --order abba --repeat 2
   ```
   It prints every sample, derives the noise `N = |A1−A2| / mean(A)` from the A/A pair, and passes an arm only when
   `G ≥ 3N`. The control arm runs first, no budget or time guard may drop an arm once the machine is billed, and the
   time limit covers start-up plus the first phase plus margin — a guard built to drop the sanity arm dropped arm A.
5. **Validity gates (VOID if any fails):** both arms do the same work (output count or size within 2%); any cache state
   is the same in both arms — disabled, or flushed per leg, and the report says which; quality is checked at the size
   and batch the timed run used.
6. **Prove the candidate ran**, after timing: a short trace or a dispatch counter for every phase the change claims.
   Profiled timings go in a separate table from unprofiled numbers.
7. **Correctness** from the operator's contract, fixed before you look: integer outputs exact, "lossless" means
   bit-exact on real inputs, and every case the change reaches is covered. Details in `references/timing-ab.md` §4.
8. **Report** correctness, dispatch proof, task scores and profiler-free timing as four separate sections. No gain is a
   result: write "no stable end-to-end gain on this workload".

## Output contract

Ceiling line; frozen config; per-sample rows and medians per arm; noise and gain (`G` vs `3N`); validity gates;
dispatch proof; quality; verdict PASS / FAIL / VOID against the frozen criteria; what was not run.

## References

- `references/timing-ab.md`: freeze, ABBA, the validity trio, dispatch proof, operator correctness, reporting.
- `references/traps-timing.md`: contamination incidents — shared inputs, shared cache, someone else's process.
- `references/where-time-goes.md`: choosing the evidence and turning a finding into a ceiling; the mechanics live in
  BBuf's `llm-torch-profiler-analysis`, `llm-pipeline-analysis` and `torch-profiler-layer-track`.
- Related: `.agents/skills/evidence/SKILL.md` (prereg, claims), `.agents/skills/nano4/SKILL.md` (a GPU job).
