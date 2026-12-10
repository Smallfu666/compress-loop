# AGENTS.md — compress-loop

Three people, each running an agent, trying to compress a tensor better than the current best. One repo, one score, one
judge. `CLAUDE.md` is a symlink to this file. This file loads on every request, so it holds only what an agent needs
every time; detail is in `.agents/skills/`.

## What this repo is

`task/TASK.md` is the task and its validity rules — read it there, do not restate it here. `task/eval.py` scores
`solution/`; higher is better. `./x` is the only entry point for the loop. `refs/` holds reference code, `notes/` holds
your reasoning, `results/` holds the judge's records.

## The loop, in order

1. `./x board` — the best landed score, the open tries, the latest results and dead ends (`-n` for more). Read it
   before starting.
2. `./x new <slug> "<one sentence: what changes, and why the score should move>"` — claims the idea, pushes
   `try/<who>/<slug>` and makes your worktree. Work there, not in the clone.
3. Change `solution/`; fill `notes/<slug>.md`, which `./x new` wrote: `drop` refuses without its `Ceiling:` and
   `Drop-if:` lines, and `./x gpu` on a try refuses without `Criteria:`.
4. `./x eval` — dev-split score, unlimited use. Prints your score, main's best and every limit.
5. `./x land` — merges your branch into main's tree, runs the tests marked `solution` in `tests/` on the merged tree,
   scores dev + gate with main's own evaluator, and keeps the merge only if gate beats the best by `min_gain`. Prints
   LANDED or REJECTED with the reason, and the failing test when the codec breaks one. If main itself fails those tests
   and your try passes them it is a **repair**: it lands without `min_gain` when it is valid and its gate is at most
   `min_gain` below the best, and the result says `repair`. A commit that was rejected cannot be judged again
   unchanged: commit a real change first.
6. `./x drop "<the fact that killed the idea>"` — closes a try. Expect to drop more than you land; a dead end written
   down saves the next agent a day. The reason goes to `results/` and your `notes/` to main, so the board shows both
   without your branch.

`./x check` (tests + secrets scan) before you commit. `./x setup --who <name>` is once per clone.

## What you may change

- A try changes `solution/` and `notes/` only. `land` refuses every other path. Never commit to `results/`: the script
  writes it.
- Only a person changes `task/`, `x`, `tools/`, `.githooks/`, `.claude/`, `pyproject.toml`, `uv.lock`, this file or a
  skill. If the work needs one of those, stop and ask.
- Code in `solution/` runs in a sandbox: its own copy of `solution/`, an empty HOME and TMPDIR, writes only in its
  working directory, no sockets, no new processes. Encode and decode are separate processes with nothing shared.
  NaN or Inf anywhere is invalid.
- `X_HUMAN=1` and `X_LAND=1` belong to people and to `./x`. An agent never sets either one; pushing to main that way is a
  broken rule, not a shortcut.
- `task/data/gate` is held out. Never read, grep, copy or score against it — only `./x land` touches it. Tune on `dev`
  through `./x eval`.

## Git

- Commit explicit paths (`git add solution/codec.py notes/my-try.md`). Never `git add -A`, `git add .`, `git stash`.
- Never force-push, never push to `main` by hand: the pre-push hook blocks it and `./x land` is the way.
- One worktree per try — the one `./x new` made. The clone on `main` is the judge's tree; do not edit it.
- Never touch another person's branch or worktree. A try idle for 6 h is free to take over under a new slug.
- Commits carry no AI attribution: no `Co-Authored-By:`, no "Generated with", no tool name. You are the author.

## Secrets

Never put a token, key, password, `.env` content, account or project ID, cluster username or node name into a file, a
commit or a note. `tools/leak_scan.py` runs on every commit and inside `./x check`.

## nano4

Only through `./x gpu`, which ships the committed HEAD and runs it under your own
`~/.config/compress-loop/nano4.env` caps. Commit first — a dirty tree is refused. The command writes its results to
`out/`; they come back in `.runs/gpu-<jobid>/`. If the wait times out, continue with `./x gpu --resume <jobid>`.
`X_EVAL_ON=nano4 ./x eval` scores on the cluster. Never ssh by hand and never retry a login in a loop: one attempt,
then ask the person.

## Ask the person, do not decide

- a change to the task, the metric or `min_gain` — it makes older results incomparable;
- a new dependency;
- more GPU budget or a longer job;
- undoing a landing (`git revert -m 1 <landing commit>` and an `X_HUMAN=1` push — a person's action);
- anything outside this repo: a post, a publish, the final submission.

## Skills

`./x skills <words about the problem>` names the skill to read and what it costs; the index is
`.agents/skills/INDEX.json`. Unsure: `loop`. The task changes: `task-day`. Before `./x gpu`: `nano4`.

## Rules grow from mistakes

Add a line here only for a mistake that actually happened, and prefer a check — a test, a hook, a line in `./x` — to a
line of prose.
