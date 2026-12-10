# Pre-registered experiments

**Core rule: the criteria are committed to git before the run starts**, as the `Criteria:` line of `notes/<slug>.md`
(a list may follow it). `./x gpu` on a try refuses while that line is empty. A number produced by a run whose criteria were
written afterwards is not evidence — it is a story.

**Scale the ceremony to the run.** A cheap run gets one review pass and basic preflight (imports, entry point,
environment, hashes); an expensive one gets the full prereg. The ceremony scales, never the commit.

## 1. Before the run

Write and **commit** (own file or an appendix section, with a commit hash you can cite):

| Field | What it must contain |
|---|---|
| **Question** | One sentence per arm. What observable, on what axis. |
| **Prediction** | Optional, but if you have one, write it down — including the direction. |
| **Falsifiers** | Numbered, each with a threshold. "F3: if the two arms' output shapes show no structural difference ⇒ the whole pair is void." Include falsifiers for *coming back empty-handed*: the instrument produced nothing, the arm never started, the code path was never reached. |
| **Claim ceiling** | The strongest sentence the result will be allowed to support. Name the scope you are NOT covering (one model, one config, n=1). |
| **Arm table** | Cheapest/most-likely-to-fail arm first, so a failure costs the least wall time. |
| **Wall budget** | Per-arm `timeout`, plus an entry gate for the expensive arm ("only start if remaining wall ≥ N min", measured, not guessed). |

**Single-factor discipline.** One arm pair differs by exactly one knob. If two knobs move together, the result
attributes to neither — say so in the prereg rather than discovering it in review.

**Order is a factor.** Alternating the order (ABBA) separates the order effect from the knob effect; run A first and
the two are collinear, and you cannot unpick them afterwards.

**Instrument resolution.** Before starting, compute what the instrument can resolve (quantisation, counter
granularity, run-to-run spread). If the expected effect is below that, the run cannot answer the question — redesign
or say so, do not spend it. `./x eval --repeat N` prints the spread of the score; `task/TASK.md` states the measured
one.

## 1b. Four ways a prereg destroys its own run

None was caught by reading the prereg; each surfaced afterwards, or as the run failed. Check all four first.

**A configuration you cannot actually run must never be the registered one.** Verify against the real caps, not the
description. Judgement: a prereg registered a parallelism its cap forbade; the run was forced to another split and the
crash became **unattributable** — nobody can separate a real bug from an unregistered change.

**Every falsifier needs a bucket for "our own instrument broke", distinct from "the code under test lacks the
capability".** Judgement: a falsifier's registered landing was `CANNOT_OBSERVE`, but the observation point produced
nothing because *our* probe passed an argument twice — filing it would have published a false statement about the
upstream library. A falsifier whose default conclusion your own bug can reach is a claim generator, not a falsifier.

**Check that each falsifier's inference holds on the target architecture.** Judgement: a falsifier treated a
per-clock rate as refuting a lane count — sound where one operation per lane per clock is the ceiling, but a packed
instruction from a newer architecture permits twice that, so the refutation does not follow. Worse, the harness's only
mix check was a mnemonic count that the packed form also matches.

**A criterion must still be able to FAIL.** After writing or repairing one, construct the input that trips it; if you
cannot, it is decoration. Judgement: a gate was "repaired" into two clauses where one copied another gate and the
other was guaranteed by the run's own cold start, so the repair deleted the check it claimed to recalibrate. In
tests the same trap: a mutation case that sets a field to the value it already had passes while verifying nothing —
assert the specific failure **reason**, not just a non-zero exit.

**Gates do not self-certify.** A criterion that decides whether other evidence may be cited is a meta-tool: it needs
adversarial review one level above a normal experiment.

## 1c. Fixtures: synthetic suites hide real behaviour

A harness tested entirely on synthetic fixtures once **rejected every real input** and would have reported it as "the
workload did not generate enough pressure"; three reviews missed it, all running the same fixtures.

- **Test at the production call site with checked-in real data.** Calling the parser directly with the flag hardcoded
  proves nothing about the caller; three mutations, including reverting the fix, left that suite green.
- **Derive every registered threshold from measured data and record the margin.** A threshold chosen by taste is
  either unfalsifiable or a permanent block: a floor 6× above what the probe can produce is unsatisfiable, and a noise
  prior of 0.1116 against CV ≤ 0.10 means the experiment cannot produce its own conclusion.

## 2. Fail-closed harness

Every precondition that would silently invalidate the run gets its own non-zero exit code, checked **where the work
runs**, not on the submitting host: wrong accelerator, wrong architecture (`uname -m`), missing assets, caches not on
the shared filesystem; a required environment variable absent — assert it; an instrumentation sentinel with a distinct
code for "captured nothing" versus "the job crashed". A precondition checked only in the plan does not exist.

## 3. Harvesting — three rules that keep being needed

1. **"Finished fast" ≠ "worked".** Read the handoff marker, not the elapsed time. A job that dies in its first seconds
   can still land in the queue's completed list.
2. **The marker's own exit status can be a false alarm.** A trailing `grep`/`tail` in the teardown path can overwrite
   the real status, and a per-arm death can hide behind a job-level `0`. Cite one authoritative per-arm signal.
3. **Score against the prereg only.** If a falsifier fires, it fires. Do not exempt it because the rest of the run
   looks good, and do not swap in a threshold the data happens to pass. If the prereg itself is defective, say so,
   record that the falsifier fired, and escalate — a different act from quietly relaxing it.

## 4. Reporting

- Every quoted number carries its scope: "5.9 ms" is not a result; "5.9 ms at 256 tokens, batch 1, this machine" is.
- Separate **the historical measurement** (which stays true) from **whether the mechanism still applies** (which new
  code can invalidate). Code moving forward does not retract a number.
- An honest INDETERMINATE beats a forced verdict: "this design cannot answer it, and here is the cheapest design that
  could". State what the run could **not** have triggered — a run that never applied pressure supports no claim about
  behaviour under pressure.
