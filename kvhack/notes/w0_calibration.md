# W0 — harness smoke and calibration

Question: can a local dev number be used as evidence about the official judge? Three questions, each PASS / FAIL /
INCONCLUSIVE. The decision rules below were committed **before** any run of this wave; numbers were added afterwards.

Harness = `kvhack/harness.py` at this branch's HEAD (after merging `fix/partial-baseline`), question-agnostic mode
(`KVH_AGNOSTIC=1`, the default). "Old harness" = `kvhack/harness.py` at `7370a1c`, also with `KVH_AGNOSTIC=1`.
All runs use one pinned model revision and one pinned dataset revision (recorded under *Run record*).
Item identity is `item_hash` (sha256 of context/question/answer_prefix/answer/task/max_new_tokens) plus `id`.

## Decision rules (written before the runs)

**A. old vs new harness.** 4 tasks × {4k, 8k, 16k} × 1 item = 12 items, run with `identity` and with v5
(`KVH_TIERS=0.2:3/2`, `KVH_POOL=31`) on both harnesses.
- PASS: every item has the same `pred` string and the same `nbytes` in old and new. Reproducibility of one harness
  against itself is checked first; a difference that also appears in the repeat is noise, not a harness change.
- FAIL: any item differs in `pred` or `nbytes` while the same-harness repeat is identical. Report the first differing
  item, its first differing token and the cause.
- INCONCLUSIVE: the repeat itself differs, so the comparison cannot attribute anything to the harness change.

**B. our agnostic flow vs NVIDIA kvpress `0c91170` question-agnostic flow.** Same ≥26 items (13 tasks × 2 at 4k,
plus 13 tasks × 1 at 16k), `identity` (no compression) on both sides. Checked separately:
1. token ids handed to the model (context ids and question+template-tail ids),
2. position ids of context and of the question,
3. question fed in one pass (kvpress) vs token by token (ours),
4. answer string and scoring function,
5. per-head mask: ours is a boolean mask, kvpress prunes to a common length and pads a layer with a "fake key".
- PASS: (1) and (2) identical, (4) identical on the items, and (3) changes no `pred` on any item.
- FAIL: token ids or position ids differ, or (3) changes a `pred`, unless the difference is shown to be unrelated to
  scoring (then say so and mark INCONCLUSIVE with the reason).
- (5) is reported as a design difference; it is not a PASS/FAIL condition for identity, which has no mask.

**C. official P 24.97 / ratio 19.34 (sub1, 30 items) vs our harness.** Full 78-item dev (`--skip 0`): `identity`,
`sub1`, `sub2`, v5 full-keep (`KVH_TIERS=1.0:3/2`) and random-keep-20 % with sub1's 4-bit quantiser (generated in the
job, not committed). P = 100 · Σscore / Σscore_identity.
- The 30-item bootstrap (10 000 draws, with replacement, stratified by task and unstratified) gives the 95 % interval
  of the P our harness predicts for a 30-item official set. PASS is not available for C: a hit only means
  "compatible, other explanations not excluded". FAIL: 24.97 outside both intervals.
- On FAIL: list the most likely judge differences, each with its cheapest discriminating experiment. The experiments
  themselves are not run in this wave unless marked.
- Sanity checks that do not depend on the official set: v5 full-keep P must be ≥97 (a lower value means the
  quantiser or the mask is broken); sub1's local ratio must be explained against 19.34.

## A. Old harness vs current harness

(filled after the runs)

## B. Our agnostic flow vs kvpress

(filled after the runs)

## C. Official 24.97 against the dev prediction

(filled after the runs)

## Dev baseline for later waves

(filled after the runs)

## Measured vs inferred

(filled after the runs)

## Run record

(filled after the runs)
