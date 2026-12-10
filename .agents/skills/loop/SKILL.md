---
name: loop
description: >
  How one agent works unattended for hours, try after try: pick an idea from the board, state the ceiling and the expected gain
  before coding, test cheapest first, decide to land or drop, keep notes/<slug>.md, ask for a different-model check,
  recover after three failures, run two or three tries at once and stop cleanly. Use when a person says "keep going",
  "work overnight", "run the loop", or hands you a try with no specific next step.
---

# Working unattended for hours

## 1. Start from the board

- `./x board` first: best gate score, open tries, the latest results and dead ends. The unique slug
  stops two people doing the same thing, and the re-score of the merged tree stops one gain from dropping another.
- Read the past `idea:` lines and the notes of tries on your axis: a dead end already written down costs a minute,
  rediscovering it costs a day. Then `./x new <slug> "<what changes and why the score should move>"`.
- One change per try: two changes in one branch make a rejection unreadable, because you cannot tell which one lost.
- The board shows the newest commit subject starting with `idea: ` on your branch. When the design changes materially
  after a rejection, replace it: `git commit --allow-empty -m "idea: <one sentence>"`. A rejected try needs a real
  commit before it can be judged again anyway.

## 2. Before coding: the ceiling and the expected gain

- Write the best score the idea can possibly reach, with the arithmetic, and the score you expect. An uncomputed ceiling once cost ~530 SU; at this scale it costs an afternoon.
- The score has a hard floor, `raw / (packed + non-.py bytes in solution/)` (`task/TASK.md`): fewest bits per value the
  transform can produce plus metadata (scales, header, tables). Code is capped, not scored. Below `min_gain`, stop.
- Write what would make you drop it now. If nothing would, you are not testing a hypothesis.
- Both go in `notes/<slug>.md` as the `Ceiling:` and `Drop-if:` lines `./x new` put there; `./x drop` refuses
  while either is empty.
- Quality: aim for a dev mean dNLL at most half the limit. dev and gate differ by about as much as the limit itself
  (five landings in the 12/07 rehearsal moved the mean by −0.003 to +0.008 against a 0.01 limit), so a try measured at
  0.009 on dev is a coin flip at the gate, not a pass.

## 3. Cheapest test first

- Cost order here: arithmetic on one tensor < one text through the codec < `./x eval` (6 dev texts, CPU model) <
  `X_EVAL_ON=nano4 ./x eval` < `./x land`. Never pay for a level before the cheaper one passed.
- The two cheap levels are in the tool: `./x eval --one <index|stem>` scores one dev text, and the reference NLL of
  the dev texts is kept between runs in the main clone's `.runs/refcache/`, keyed by the task version and the model
  (dev only; `land` never reads it, so nothing it holds can reach a landing). A sweep over one parameter is then a
  shell loop outside `solution/` — no new code in the repo:
  ```bash
  mkdir -p /tmp/sweep && for k in 8 12 16; do
    sed "s/^K = .*/K = $k/" solution/codec.py > /tmp/sweep/codec.py
    ./x eval --solution /tmp/sweep --items
  done
  ```
  Each variant is a full dev run; compare the total line, and use `--one` only to reject a variant before paying for
  all six texts.
- A smoke must take every path the real run takes. In one earlier project four of five GPU smokes failed after the CPU tests
  were green — missing checkpoint, missing export, infinite recursion, wrong constant.
- Test the measurement before the idea: a parser checked only on synthetic input once produced wrong verdicts.
- Prove the new path ran — move one number and watch the score, or print the branch taken. One dropped
  line once served unmodified code across nine arms.
- Size is deterministic, time is not: a size difference is real, a timing one needs repeats.

## 4. When to drop

- Drop when the gain is under the noise floor and you can name no structural reason it grows; when the cheapest test
  contradicts the ceiling; when the next step needs a file only a person may change (ask, then drop); when two
  failures point at the same fact.
- `./x drop "<the fact that killed the idea>"`: "2-bit KIVI costs 0.028 dNLL here, the limit is 0.01" beats "did not
  work". Drop writes the reason into `results/` and merges your `notes/` into main, so `./x board` shows both — the
  one-line fact and the file with the argument — without anyone fetching your branch.
- A loop that only lands is a loop that is not trying.

## 5. notes/<slug>.md

`./x new` writes the template. Fill `Ceiling:` and `Drop-if:` before coding (`drop` refuses without them) and
`Criteria:` before any GPU job (`./x gpu` refuses without it). Written before the run and corrected after: the idea in one line; ceiling and expected gain with the arithmetic; what
changed; the numbers with their command and commit (dev score, worst per-item dNLL, bytes, seconds); the fact learned;
the next step or the DEAD line. Rewrite a wrong paragraph instead of striking it through, and commit it in the try.

## 6. Ask for a different-model check

Ask the person to run one when the try would become the new best and you cannot explain why it works; before a big GPU
spend; when a number contradicts your ceiling; after three failures; or when you notice you are arguing that your own
result is fine — agreement is not verification. Give the checker the branch, the claim, the numbers, the notes
and an adversarial brief: one pre-run review by another model family caught an arm needing ~136 GiB of index
tensors where the author had estimated 0.7 GB. Review only the change.

## 7. Three failures in a row

- Stop adding a fourth parameter. Three failures on one axis is evidence about the axis, not about the knob.
- Re-read the three drop reasons and write the joint fact: what do they rule out? On 8B models entropy
  coding over int8 bought only 4-8% — three coder failures mean the gain is elsewhere.
- Check the failures are real; a measurement bug looks exactly like a dead idea (§3). Re-run one with the score and the
  path printed.
- Then take one of: another axis, a different-model check (§6), or a decision from the person. Do not quietly continue
  on the same axis.

## 8. Two or three tries at once

- Safe by construction: each try has its own branch and worktree, and `land` scores the merged tree, so the second
  landing is judged against the first. Two lands at once: one lands, the other prints "main moved while judging".
- Keep them on different axes, and read `./x board` between them: someone else's open try on your axis is a reason to
  pick another.
- GPU: one job at a time per person, waited on in the background, never a polling loop — each wake re-bills the whole
  context. `./x gpu` prints the job id; `./x gpu --resume <jobid>` continues a wait that timed out.
- `./x eval` is cheap and CPU-only: run it as often as you like and spend GPU on the one measurement that needs it.

## 9. Then the next one

`land` ends a try when it lands, and `drop` ends it by hand; a REJECTED try is still open, so fix it and land
again or drop it. None of that ends the session. Go back to §1 and take the next idea until the stop time the person gave
you, the budget runs out, or §7 says to ask. Without a stop time, stop after six tries and report.

## 10. Stop cleanly

- Commit, then `land` or `drop`. An unclosed try sits on the board as someone else's temptation until it goes stale
  after 6 h.
- Write the next step into the notes before you stop, even out of context or time; the next agent starts from it.
- No live children: stop background shells and sub-agents by PID, never `pgrep -f '<string>'`, which matches its own
  command line — five such loops once spun for 16 h after the work ended. To stop a `land`, kill its process
  group; the next `land` prunes the worktree of a dead one.
- Say what you did not run: "dev 1.31, not landed, gate untested" is a report, "improved" is not.
