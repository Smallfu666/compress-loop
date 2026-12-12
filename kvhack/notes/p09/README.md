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

## Result

**Run 1** (job 527166): failed on the first item with `KeyError: 'SINK'`, wrapper bug; 0 rows. Fixed at cbbe116 and
covered by a real-pack test.

**Run 2** (job 527172, remote name p10): H200, 3:35, rc 0, 18 rows. Maximum item time 23.4 s.

| item family | n | rows with a trigram reference | copy-eligible K / V / both | residual saving (order-0) | deletable rows | deleted mass, item p99 |
|---|---|---|---|---|---|---|
| MRCR dev | 6 | 13–30% | 1.6–6.2% / 1.4–5.5% / 0.9–4.0% | 2.1–4.9% | 0.35–1.78% | 0.038–0.277 |
| MRCR validation | 3 | 13–31% | 1.9–5.1% / 1.6–3.9% / 1.1–2.9% | 2.3–5.4% | 0.41–1.17% | 0.026–0.135 |
| RULER 8k | 6 | 6–52% | 0.3–5.9% / 0.2–7.8% / 0.2–3.8% | 0.5–5.1% | 0.05–1.91% | 0.016–0.386 |
| LongBench dev | 3 | 6–13% | 0.4–0.9% / 0.3–0.9% / 0.2–0.5% | 0.5–1.1% | 0.07–0.22% | 0.016–0.047 |

Pooled over the 18 items, from the written totals:
- **Residual coding:** saves 2.21% of body-row bits. The largest single item is 5.41%.
- **Deletion:** deletable rows are 0.67% of kept rows; the largest single item is 1.91%.
- **Attention mass of those rows:** 11.8% of the 6,324 (query head, query) masses exceed 1%. The pooled p99 is
  therefore far above 1%, and the largest per-item p99 is 0.386.
- **Copy-eligible under trigram references:** 2.7% of K rows and 2.7% of V rows. This is consistent with P08's 2%
  saving from #94 on the same items.

**Pre-registered outcome:** both paths fail.
- Residual coding: 2.21% < 5%.
- Deletion: 0.67% < 5%, and the p99 mass exceeds 1% in every item.

So this line stops: no codec change and no further GPU.

**Observed:**
- Rows that repeat an earlier trigram exist (18% of kept rows), but few are close enough in KLT symbols to copy or
  to code cheaply as a residual.
- The few that could be deleted still draw attention: the drift is not negligible.

**Suspected cause** (not tested): K and V depend on the whole prefix, so the same trigram in a different context
gives a different row, except in the early layers.
