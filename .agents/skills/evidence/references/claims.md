# Claims: one kind per sentence

The failure this prevents: a sentence that mixes evidence kinds reads stronger than any of its parts. "The codec is
memory-bound and we measured 68% bandwidth" is one measurement plus one inference, and the inference does the work.
Tag every sentence that carries a number, with the three tags `.agents/skills/compression/SKILL.md` already defines:

| Tag | What backs it | What it cannot do |
|---|---|---|
| **[here]** | measured in this repo, on this task version — name the commit | says nothing about another model, text or split |
| **[R]** | measured in an earlier project, with its own codec and setting — name them | is not a fact about this repo until re-run |
| **[idea]** | untested suggestion | never a fact; never in a verdict line |

- **One sentence, one tag.** A claim that needs two kinds becomes two clauses, each tagged.
- **Mechanism and consequence need separate evidence.** "The scales are unbounded" (source) does not give "the score
  degrades in practice" (measurement).
- **Two readouts of one counter are not corroboration**: check whether the second source is another exit of the same
  number before calling it independent.
- **Never upgrade a tag because the conclusion feels obvious.** [idea] stays [idea] until something ran.
- **Every claim is backed by a test or a measured run named with its version** — commit, task version, command
  (2026-12-10). A claim broader than that evidence is not a claim.
- **Retract, do not rewrite.** Downgrade in place, keep the old value visible with the date and what overturned it,
  and keep a short RETRACTED list: the cheapest defence against re-deriving a dead number.
