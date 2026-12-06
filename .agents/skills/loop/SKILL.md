---
name: loop
description: >
  How one agent works a try unattended for hours: pick an idea from the board, state the ceiling and the expected gain
  before coding, test cheapest first, decide to land or drop, keep notes/<slug>.md, ask for a different-model check,
  recover after three failures, run two or three tries at once and stop cleanly. Use when a person says "keep going",
  "work overnight", "run the loop", or hands you a try with no specific next step.
---

# Working one try for hours

## 1. Start from the board

- `./x board` first: best gate score, open tries, every past result and dead end. Two agents improving one baseline
  once let the second merge drop the first gain (R_researcher §5.2); the unique slug and the merged re-score prevent it.
- Read the past `idea:` lines and the notes of tries on your axis: a dead end already written down costs a minute,
  rediscovering it costs a day. Then `./x new <slug> "<what changes and why the score should move>"`.
- One change per try: two changes in one branch make a rejection unreadable, because you cannot tell which one lost.

## 2. Before coding: the ceiling and the expected gain

- Write the best score the idea can possibly reach, with the arithmetic, and the score you expect. P3's first lesson:
  an uncomputed ceiling once cost ~530 SU; at this scale it costs an afternoon.
- The score has a hard floor, `raw / (packed + data + code)` (`task/TASK.md`): fewest bits per value the transform can
  produce, metadata cost (scales, header, tables), your own code's cost. If the expected gain is under `min_gain`, stop.
- Write what would make you drop it now. If nothing would, you are not testing a hypothesis.

## 3. Cheapest test first

- Cost order here: arithmetic on one tensor < one text through the codec < `./x eval` (6 dev texts, CPU model) <
  `X_EVAL_ON=nano4 ./x eval` < `./x land`. Never pay for a level before the cheaper one passed.
- A smoke must take every path the real run takes. R_researcher: four of five GPU smokes failed after the CPU tests
  were green — missing checkpoint, missing export, infinite recursion, wrong constant.
- Test the measurement before the idea: P3's second lesson, a parser that produced wrong verdicts on synthetic input.
- Prove the new path ran — move one number and watch the score, or print the branch taken. P3's incident: one dropped
  line served unmodified code across nine arms.
- Size is deterministic, time is not (R_researcher §2): a size difference is real, a timing one needs repeats.

## 4. When to drop

- Drop when the gain is under the noise floor and you can name no structural reason it grows; when the cheapest test
  contradicts the ceiling; when the next step needs a file only a person may change (ask, then drop); when two
  failures point at the same fact.
- `./x drop "<the fact that killed the idea>"`: "2-bit KIVI costs 0.028 dNLL here, the limit is 0.01" beats "did not
  work". The board is the only place a dead end survives.
- A loop that only lands is a loop that is not trying.

## 5. notes/<slug>.md

Written before the run and corrected after: the idea in one line; ceiling and expected gain with the arithmetic; what
changed; the numbers with their command and commit (dev score, worst per-item dNLL, bytes, seconds); the fact learned;
the next step or the DEAD line. Rewrite a wrong paragraph instead of striking it through, and commit it in the try.

## 6. Ask for a different-model check

Ask the person to run one when the try would become the new best and you cannot explain why it works; before a big GPU
spend; when a number contradicts your ceiling; after three failures; or when you notice you are arguing that your own
result is fine — agreement is not verification (P2 §3). Give the checker the branch, the claim, the numbers, the notes
and an adversarial brief: R_researcher's pre-run review by another model family caught an arm needing ~136 GiB of index
tensors where the author had estimated 0.7 GB. Review the delta — P2 warns self-review overshoots into false positives.

## 7. Three failures in a row

- Stop adding a fourth parameter. Three failures on one axis is evidence about the axis, not about the knob.
- Re-read the three drop reasons and write the joint fact: what do they rule out? R_researcher measured that entropy
  coding over int8 bought only 4-8% (16% over FP8) — three coder failures mean the gain is elsewhere.
- Check the failures are real; a measurement bug looks exactly like a dead idea (§3). Re-run one with the score and the
  path printed.
- Then take one of: another axis, a different-model check (§6), or a decision from the person. Do not quietly continue
  on the same axis; the person is accountable for the result (P2 §1).

## 8. Two or three tries at once

- Safe by construction: each try has its own branch and worktree, and `land` scores the merged tree, so the second
  landing is judged against the first. Two lands at once: one lands, the other prints "main moved while judging".
- Keep them on different axes, and read `./x board` between them: someone else's open try on your axis is a reason to
  pick another.
- GPU: one job at a time per person, waited on in the background, never a polling loop — each wake re-bills the whole
  context (hub §3). `./x gpu` prints the job id; `./x gpu --resume <jobid>` continues a wait that timed out.
- `./x eval` is cheap and CPU-only: run it as often as you like and spend GPU on the one measurement that needs it.

## 9. Stop cleanly

- Commit, then `land` or `drop`. An unclosed try sits on the board as someone else's temptation until it goes stale
  after 6 h.
- Write the next step into the notes before you stop, even out of context or time; the next agent starts from it.
- No live children: stop background shells and sub-agents by PID, never `pgrep -f '<string>'`, which matches its own
  command line — five such loops once spun for 16 h after the work ended (hub §5.2). To stop a `land`, kill its process
  group; the next `land` prunes the worktree of a dead one.
- Say what you did not run: "dev 1.31, not landed, gate untested" is a report, "improved" is not.
