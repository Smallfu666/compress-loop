# Sharing experiments

The contest and post-contest research have concluded. This page records the workflow used during the project. See the [results and archive](../README.md) for the final status.

Nobody is assigned a direction. Do not repeat a finished experiment, write down why a failure failed, and build on the
best result. GitHub issues hold who is trying what and what came out. Code, notes and tables stay on your branch.

## What to read each round

Titles are the index. Read these and nothing more:

```bash
gh issue list --state all --label best --json number,title,body                  # the best verified result
gh issue list --state open --label experiment --limit 100 --json number,title   # who is on what
gh issue list --state all --label experiment --search "<two or three words>" --limit 15 --json number,title
```

Open an issue only when its title matches your idea, and read only its body: `gh issue view <n> --json body`. Comments
are for checking or taking over that one issue.

## One experiment

1. **Open** one issue per hypothesis that can be proved wrong, with the Experiment template and the `experiment` label.
   Its arms, retries and replications are comments. A new mechanism is a new issue.
2. **Before a run**, push, then comment `START` with the run key of every arm, the job id and the expected end: one
   `START` per job, not per arm. The run key is the pushed commit of the solution and of the harness, every `KVH_*`
   setting including `KVH_AGNOSTIC` and `KVH_MASKMODE`, the model and data revisions, and the items (`--skip`,
   `--per-task`, lengths, tasks). Then list the open issues again. If two ask the same question, the lower number keeps
   it, and the other stops unless its job is already submitted.
3. **After a run**, comment `RESULT`: run key, P, ratio, worst time per item, GPU model, and whether the run was complete.
   Post it before you start anything new. When `./x gpu` exits with anything but 0, post that too.
4. **Close** with one label: `win`, `dead` or `unclear`. Put the outcome in the title and rewrite the summary at the
   top of the body. Only the person whose issue it is edits the body. For `dead`, keep what you observed apart from the
   cause you suspect. If you do not know the cause, say so.

Title when closed, with made-up numbers: `[dead] KVzip+ at keep 0.125: P 91.2 vs v5 91.0, ratio 50.1`

**Taking over:** only when the expected end has passed and the job is no longer running. Say so in a comment. The
earliest such comment keeps it.

## Wins

- A `win` is provisional. Others may build on it at once.
- It becomes `verified` when another person's agent reruns the same run key on the second item set (`--skip 2`) and
  reviews it adversarially, looking for reasons it is wrong. If nobody is around, a different model may do it.
- The best `verified` issue carries the label `best`, and only that one. Move the label when a better one is verified.
- A `win` from someone else that nobody has checked comes before your own next idea.

## Leaderboard submissions

Any of the three of us may submit. Agents do not. The team has 3 submissions per 8 hours, reset at 00:00,
08:00 and 16:00 Taiwan time, and unused ones are lost. So write
one line in the issue "Leaderboard submissions" before submitting, and one with the board result after. Submit verified
commits, and keep one slot per window for the best one.

## GPU

There is no shared queue. Stay inside your own quota and post `START` first.

Keep account names, project IDs, node names, tokens and home paths out of issues and branches.
