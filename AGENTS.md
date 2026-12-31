# AGENTS.md — compress-loop

Three members, independent experiments, one shared evidence base. `CLAUDE.md` points here.

## Archived contest and research

The contest ended on 13 December 2026 and research stopped on 31 December 2026. Start with [the final results](RESULTS.md). Keep experiments, scheduling and submissions stopped unless the owner explicitly opens a new study. The rules below document the workflow used during the project.

Start at [kvhack/README.md](kvhack/README.md) and [research log](kvhack/notes/log.md). The Qwen3-8B contest uses
`kvhack/harness.py`, not the CPU practice judge. Work on your own branch/worktree and use question-agnostic evaluation.
Read only relevant notes/skills. Keep raw data, logs and model caches local.
Do not tune on hidden/official evaluation data. Coordinate official submissions with the team; only a person submits.
Research candidates may change `kvhack/solutions/` and their own notes; shared harness, tooling, rules and dependencies
need a reviewed PR. Never edit someone else's branch or change an already submitted artifact.

Every round, so that no agent repeats another's work ([kvhack/SHARING.md](kvhack/SHARING.md) has the commands):

1. Read the `best` issue and the titles of the open ones, and search titles for your idea. Read no more than you need.
2. One issue per hypothesis. Comment `START` before a run and `RESULT` after it, before anything new.
3. Push your research branch after every commit, never `main`.
4. Close with the outcome in the title. A failure says what was observed and, separately, the suspected cause.
5. Check someone else's unchecked `win` before your own next idea.

## Practice loop (inactive during the contest)

`./x board` first; `./x new <slug> "<what changes and why the score should move>"`; work in the worktree it made;
`./x eval` as often as you like; `./x land` to propose it; `./x drop "<the fact that killed the idea>"` to close it.
Skill `loop` is the discipline — ceiling before coding, cheapest test first, land or drop.

## Practice judge boundaries

- A try changes `solution/` and `notes/` only. `land` refuses every other path. Never commit to `results/`: the script
  writes it.
- Only a person authorizes changes to `task/`, `x`, `tools/`, `.githooks/`, `.claude/`, `pyproject.toml`, `uv.lock`, this file or a skill.
- Code in `solution/` runs in a sandbox: its own copy of `solution/`, an empty HOME and TMPDIR, writes only in its
  working directory, no sockets, no new processes. NaN or Inf anywhere is invalid.
- `X_HUMAN=1` and `X_LAND=1` belong to people and to `./x`. An agent never sets either one.
- `task/data/gate` is held out. Never read, grep, copy or score against it — only `./x land` touches it.

## Practice checks (not required for contest-only notes/solutions)

`./x check` is the whole suite: about three minutes, and it downloads a model. Not needed on every commit; the
pre-commit hook already runs the secrets scan.

| you changed | run |
|---|---|
| `notes/`, `solution/` | nothing: `./x eval` scores the codec and `land` runs `pytest -m solution` |
| `x` | `uv run --frozen pytest tests/test_x.py tests/test_landing.py tests/test_repair.py` |
| `task/eval.py`, `task/run_codec.py` | `pytest tests/test_eval.py tests/test_sandbox.py tests/test_contract.py` |
| `tools/nano4/` | `pytest tests/test_nano4.py` (Linux) |
| a framework PR | `./x check` once, before opening it |

## Git

- Commit explicit paths (`git add solution/codec.py notes/my-try.md`). Never `git add -A`, `git add .`, `git stash`.
- Contest research is shared on branches and integrated by reviewed PR when useful; practice research moves `main` through `./x land`. Framework changes use reviewed PRs. Never push
  to `main` by hand, never force-push.
- One worktree per try; for the practice loop use the one `./x new` made. The clone on `main` is the judge's tree; do not edit it.
- Never touch another person's branch or worktree. A try idle for 6 h is free to take over under a new slug.
- Commits carry no AI attribution: no `Co-Authored-By:`, no "Generated with", no tool name. You are the author.

## Secrets

Never put a token, key, password, `.env` content, account or project ID, cluster username or node name into a file, a
commit or a note. `tools/leak_scan.py` runs on every commit and inside `./x check`.

## nano4

Only through `./x gpu`, under your own caps in `~/.config/compress-loop/nano4.env`, from a committed tree;
`--resume <jobid>` after a timeout. Never ssh by hand, never retry a login in a loop: one attempt, then ask. Skill
`nano4` has the rest.

## Ask the person, do not decide

- a change to the task, the metric or `min_gain` — it makes older results incomparable;
- a new dependency, more GPU budget, or a longer job;
- undoing a landing (`git revert -m 1 <landing commit>` and a person's push);
- anything outside this repo: a post, a publish, the final submission.

## Rules grow from mistakes

Add a line here only for a mistake that actually happened, and prefer a check — a test, a hook, a line in `./x` — to a
line of prose.
