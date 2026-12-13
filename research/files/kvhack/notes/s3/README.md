# S3: keep what the source text marks as new, against attention mass at equal rows (CPU, Qwen3-0.6B)

**Idea.** Relations in a context are carried by the slots that vary (names, numbers), while their frames repeat. The
text alone can mark them, with no attention, assets or question.
- **Selector N:** each position scores 2 if its token trigram is new in the document, plus 1 if the token is new,
  plus 1/(the token's document count).
- **Control M:** SnapKV-like window-query attention mass summed over layers and heads (KVzap's role in v10).
- Both keep the same positions in every layer and head, with 4 sinks and the last 64 positions forced in, at the same
  row count.
- Evicted rows are masked out.
- `compress` receives `input_ids`, so N is computable at 8B.

**Prior work.**
- #90 used same-token rows as a lossless *coding* context, not selection.
- #113 N6 reused KV across repeated spans; here repeated frames are dropped.
- No KVzap, replay, KLT, rANS, dictionary or low rank.

**Task.** It is new and is not P11's.
- A registry of 40 vault names → 6-digit codes, each followed by 2 randomly composed filler sentences, so the filler
  is not verbatim repeated.
- 20 questions per document, each answered greedily (10 new tokens) after the prefix.
- Hit = the code appears in the answer.
- **First check:** the full cache must answer ≥ 80%, or the task is invalid and the run stops.

**Bytes.** Both arms have identical row counts, and a naive archive (fp16 kept K/V of all layers plus int32 positions)
is written with `torch.save` per arm. These are real `torch.save` sizes of that naive archive, not of v10's codec; at
equal rows v10's bytes would also be about equal.

## Gate, fixed before the run

- **Screen** (seeds 201, 202; 40 questions): at keep .20, N hits ≥ M hits + 10 points **and** N ≥ 0.9 × full.
  Keep .10 is reported too.
- **Verification** only if the screen passes: fresh seeds 203–205 (60 questions) with the same rule.

## Result: screen (seeds 201/202, 40 questions, local CPU, 2 threads, rc 0, 666 s)

| arm | rows per document | `torch.save` bytes (seed 201) | hits |
|---|---|---|---|
| full | 1545 / 1539 | 177,201,185 | **39/40** (the task is valid) |
| M keep .20 | 309 / 308 | 35,441,889 | 4/40 |
| N keep .20 | 309 / 308 | 35,441,889 | 2/40 |
| M keep .10 | 154 | 17,664,609 | 4/40 |
| N keep .10 | 154 | 17,664,609 | 2/40 |

**The gate fails**, so there was no verification run.
- **Observed:**
  - Byte sizes are identical between arms at each keep.
  - M and N share 139 of about 308 rows at .20.
  - Both selectors collapse once all layers and heads must keep the same positions. N is lower still.
- **Suspected cause:**
  - The answer is copied through the frame ("… vault is") and the name, not through isolated new tokens. Dropping the
    repeated frame removes the binding the copy needs.
  - Even a perfect selector could keep only about 241 free rows for the roughly 320 key and code tokens.
  - A selector shared across heads is also much weaker than per-head selection.

Text novelty is not a usable source of relations here.
