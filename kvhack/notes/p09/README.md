# P09: can kept rows be rebuilt from earlier kept rows? (go/no-go diagnostic)

**Question.** Under content-adaptive retention at fixed steps (K 1.6, V 1.5, keep .20, sinks and tail kept), which
kept rows are replaceable by an earlier kept row of the same head?

**Two follow-ups this decides:**
- **deletion:** drop rows that are replaceable and low-scored, and hand the budget to rows that are hard to replace;
- **reference + sparse correction:** code a row as an earlier row's symbols plus a residual.

**Why measure first.** #94 already copies rows whose error stays within 1.35× of direct coding, at about 2 bits a
row. Deleting those same rows can save only that flag cost, while it shifts the softmax denominator. So deletion is
worth a run only if replaceable rows are frequent *and* carry little attention. Residual coding targets the rows
#94 cannot copy.

**Method** (`diag.py`; the encoder is wrapped, its archive is unchanged):
- On a `KVH_REUSE=0` pack, the exact quantized symbols of every kept body row are captured.
- A row's reference is the last kept occurrence of the same token trigram in the same layer and head. This is
  question-agnostic: context tokens only.
- **Copy-eligible:** squared error of copying the reference's symbols ≤ 1.35 × the row's own quantization error, in
  step units.
- **Residual saving:** for rows with a reference that are not copy-eligible, the per-column order-0 bits of the
  symbols minus the bits of (symbols − reference), less 1 bit per row. It is reported as a fraction of all body-row
  order-0 bits.
- **Deletion drift:** rows whose K and V are both copy-eligible and whose KVzap score is in the bottom quarter of the
  head's kept body rows. For these, the attention mass over the encoder's context query window, using keys before
  quantization, and Δlse = −log(1 − mass).
- CPU tests: `pytest kvhack/notes/p09/test_diag.py`, covering exact duplicates and near-duplicates on synthetic
  captures.

**Items:** 18 of P08's pre-registered items. MRCR dev [2::4] (6), MRCR validation [0::4] first 3, RULER 8k
[3::4] (6), LongBench dev [3::6] first 3.

## Pre-registered decision (before the run)

- **Residual coding:** build it only if the pooled residual saving is ≥ 5% of body-row bits. Bits are weighted by
  each item's total. The order-0 estimate is optimistic against the context coder, so the bar is high on purpose.
- **Deletion:** screen it on GPU only if deletable rows are ≥ 5% of kept rows **and** the 99th-percentile deleted
  mass is ≤ 1%.
- If neither passes, stop this line. No codec change and no further GPU.
- Not an archive size and not a contest score.
