# Verify a claim by running it

Use when you are about to assert "this is a bug", "the fix works", "the gain is real"; not for "do the tests pass".

## The rule

**One claim per artifact set.** Never batch claims into one switcher, runner or run; each claim gets its own
`switch_<subject>.py` and its own log, so a difference is attributable to it.

1. **Define the variants.** Minimum HEAD (the control, which must fail by assertion) and the patch (which must pass
   on the same input); more only when the claim needs them (2026-11-23: one run tested base and reported the fix).
2. **Run every variant through the real entry point on identical input** (seed, config, environment, fixtures); the
   only change is the switcher's one substitution, and each variant's stdout goes to its own log.
3. **Parse the logs mechanically, then read the parser's table.** Never eyeball raw stdout; report only what it says.
4. **Verdict from the table:** the variants differ on the measured quantity → confirmed, quote both rows; identical →
   invalidated, retract the claim; no records in a log → unknown, fix the runner or the regex.

Inference — source reading, "it clearly does X", an eyeballed log — never substitutes for a parsed comparison.
**Verified only if all three hold:** the condition was *triggered*, every variant's output was *captured* in its own
log, and each variant's parser row is *cited*.

## Entry point

Real code run one level below the user's entry point can "verify" a non-bug: a wrapper may validate or mutate arguments
first. A claim is verified only if the **user-facing entry point** gives observably different output between HEAD and
HEAD+patch; identical output there means it is not the bug claimed.

- Copy the shape of `tests/test_contract.py`: it drives the codec through `judge.roundtrip` in `task/eval.py`, as
  `./x eval` does, instead of importing `solution/`.
- A repro goes through the real argument resolution, not a lower function (2026-12-10): a launch "bug" reproduced by
  calling a helper directly, skipping the hook that sets a default, cost a whole lane to disprove — the command booted.

## Which tree ran

- Print the imported module's `__file__` in every base/head log (2026-12-10): a "fails on old head" log had imported
  another tree.
- Print `git hash-object <__file__>` computed **where the test ran** and compare it with the named commit's blob
  (2026-12-10): a log naming the right commit ran a stale archive of another tree. A hash taken from git describes the
  commit, not what ran.
- Every claim is backed by a test or a measured run **named with its version** — commit, task version, command
  (2026-12-10). A claim broader than its evidence is the reviewer's first target.

## What does not count as running it

`grep`/regex/AST search; `assert pattern in source`; "I read the code carefully"; `python -c`, heredocs, one-shot tool
calls; "the tests would catch this" without running them; "CI is green"; a subagent reading the source; calling the
library function the CLI calls; reproducing the failing primitive in isolation; calling `__exit__` directly. **A
stubbed run is not a run:** a test that passes with stubbed modules shows the Python logic only.

**If you cannot run it:** say so, do not reason toward a conclusion, and give the exact command that would settle it.
If you can run it, run it — do not ask first.
