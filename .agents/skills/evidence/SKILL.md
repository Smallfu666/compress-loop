---
name: evidence
description: Prereg, noise floor, which tree ran, what counts as proof. Use before a number leaves your notes as a claim.
---

# Evidence discipline

A number whose criteria were written afterwards is a story, not evidence. `loop` owns the ceiling and the drop rule
(`.agents/skills/loop/SKILL.md` §2, §4); this skill owns what makes a measurement citable.

## Workflow

1. Before a run whose numbers will be quoted, write and commit the prereg — question, falsifier, claim ceiling,
   criteria — in `notes/<slug>.md`, criteria under its `Criteria:` line (`./x gpu` checks it) → `references/prereg.md` §1–§2. `tools/nano4/gpu.sh` refuses a dirty tree, so the
   prereg is committed anyway; the criteria block inside it is what a reviewer scores against.
2. A bug claim: falsify it by running HEAD against the patch through the real entry point →
   `references/verify-a-claim.md`.
3. Harvest from the marker and the per-run files, never from elapsed time → `references/prereg.md` §3.
4. Write the claim with its kind and its version, one kind per sentence → `references/claims.md`.
5. Anchors, counts and digests: paste them from the tool that produced them, unaltered → `references/verify-a-claim.md`.
6. A fact changed: retract or downgrade it in place, the old value still visible → `references/claims.md` §4.

## Topic → reference

| Situation | Read |
|---|---|
| Prereg fields, criteria defects, instrument resolution, real fixtures, fail-closed harness, harvest, reporting | `references/prereg.md` |
| Claim kinds, code version, claim ceiling, retracting | `references/claims.md` |
| Prove or disprove a bug by running it; entry-point discipline; the artifact set | `references/verify-a-claim.md` |
| Known pitfalls: harness scripts, freeze/compare guards, markers, status files, log parsers, scorers | `references/traps-harness.md` |
| Where the time goes, before a perf claim | `.agents/skills/perf/SKILL.md` |
| A GPU job's caps, environment and triage | `.agents/skills/nano4/SKILL.md` |
