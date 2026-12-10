---
name: task-day
description: >
  The first hours after the real problem is announced: a person and one agent turn the rules into task/TASK.md and a
  new task/eval.py, choose the dev/gate split, measure the noise floor and set min_gain above it, add positive and
  negative controls, push with X_HUMAN=1 and land the baseline again. Use when the practice task is replaced, when the
  metric or the data changes, or when someone asks how to change the task.
---

# Day one: the real task

A person with one agent, before anyone starts a try. The loop is only as good as this file pair, and the agent must not
own the metric: an agent that optimises a number will also find the ways to move it without doing the work.

## 1. Answer the rules, in writing

Read the hackathon rules and answer these in `TASK.md` before touching code: what is compressed and the exact score
(ratio, quality, speed or a mix); what counts as size — decoder code, tables, scales, a model file the decoder needs;
the judge's time and memory limits and its hardware; whether there is a hidden test set, how many submissions, and
whether the repo is public; whether pretrained models, outside code and agents are allowed. Anything the rules do not
answer is a question for the organisers, not a guess.

## 2. task/TASK.md

Agents read it every time (AGENTS.md points there instead of restating numbers): input and output, what a solution must
provide, the score formula and direction, the validity rules with their numbers, how the code is run, the splits and
`min_gain`. Under a page. Do not write the current best into it; the board has that.

## 3. task/eval.py, same contract

`./x` calls it exactly this way, in a fresh checkout of main, and nothing else:
`task/eval.py --solution <dir> --split dev|gate --out <file>`. Locally under `uv run --frozen python`; with
`X_EVAL_ON=nano4`, inside a GPU job that must write `out/result.json`. What it must do:

- write JSON `{"score": <number>, "valid": <bool>, "reasons": [<str>], "metrics": {...}}` to `--out`; higher score is
  better; `metrics` is stored and printed, so it must be finite and JSON-serialisable (no NaN, no numpy scalars);
- **exit 0 whenever it judged**, also when the solution is invalid (`valid: false` plus `reasons`). A non-zero exit or a
  missing file makes `./x` say "the evaluator itself failed … this is not a score" and abort the land — so catch a bad
  solution and report it, and let a broken evaluator crash loudly;
- read only what it needs from `task/`, never from `solution/` outside the declared interface;
- run from a plain clone: dependencies in `pyproject.toml`, data in `task/data/`.

`x` reads one field of `task/task.json`: `min_gain`. The rest of that file is the evaluator's own configuration. The
practice evaluator also gives you `task/run_codec.py`: two processes, a sandbox (own copy of `solution/`, empty HOME and
TMPDIR, no sockets, no new processes), `solution/` counted by bytes, code capped. Keep that discipline if the new task
has the same shape; if not, replace both files — but the sandbox is what makes a score mean something, so do not drop
it silently.

## 4. dev and gate

- `dev` is what agents tune on, through `./x eval`, unlimited: big enough to steer, small enough to run in minutes.
- `gate` is scored only by `./x land` and never shown per item. It must be disjoint from `dev` and from anything an agent
  can read. One project's case: a range check calibrated on other text zeroed 489-588 legitimate values and harmed
  every continuation, and the dev set said nothing.
- If both splits are tiny, say so in `TASK.md`; the practice task's own line is that a good score says little about
  other models.

## 5. The noise floor, then min_gain

Score the *same* solution three times through the exact pipeline (same split, machine and command) and write the three
numbers down. Before the new task is on main, `./x eval` refuses a tree whose `task/` differs from `origin/main` (prose
aside), so run `task/eval.py --split dev` directly, or push the task first. Set `min_gain` above their spread: `land` rejects a candidate unless gate is above `best × (1 + min_gain)`,
so a 0.3% floor with `min_gain` 0.5% is honest, and `min_gain` 0.5% over a 2% floor is noise farming. An
improvement below the floor is a tie. If size is deterministic and only timing varies,
the size floor is 0 and the time limit is what needs margin.

## 6. Controls, before anyone optimises

- Positive: a solution that must pass and score what you expect — the practice one is a lossless codec, valid, `dNLL` 0,
  score just under 0.5. If it fails, the evaluator is wrong, not the codec.
- Negative: a solution that must be invalid — zeros, a truncated decode, a shape change. `tests/test_eval.py` holds one
  of each, and `tests/test_sandbox.py` holds codecs that cheat. Before the first try, ask a fresh agent to get a high
  score without compressing; on the practice task that found three ways in an hour.
- Keep them as tests: a control run once by hand proves the evaluator worked that afternoon, a test proves it still does.

## 7. Publish it

A person does this, because a task change moves everyone's baseline. In the clone on `main`: `git pull --ff-only` before
editing, then commit the task files and their tests by path, `./x check`, `X_HUMAN=1 git push origin main`. If the push
is refused because main moved, `git pull --rebase` and push again.
Then land the baseline again: the board has no best for the new task version, so the next `./x land` sets it — a try
that merely reproduces the baseline lands and becomes the reference everyone is measured against.

## 8. What a task change does to the board

`x` versions the task by hashing the tracked files under `task/` except `*.md` (`git ls-tree -r main task/`). So a change
to `eval.py`, `run_codec.py`, `task.json` or `task/data/` starts a new version: older results show as "[older task
version, not comparable]" and `land` ignores them. A change to `TASK.md` alone does not — prose is not a criterion
(`tests/test_landing.py` pins this). Tell the team which it was: not comparable means old numbers cannot be quoted next
to new ones, not that they were wrong.
