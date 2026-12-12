# N7d — the 8×4 head-group matrix on a decision endpoint

ds-N7d, 2026-12-13. Branch `research/ds-latent`. Budget 26.6 SU for the main run, ~33 SU total with the
gate. Time box 90 min. Deliverable `reports/n7d.json`.

## What changed from N7c

N7c measured the teacher-forced gold-answer likelihood and its own positive control falsified it: the
all-groups 2-bit cell scored **better** than the untouched cache (dP −68.8), and 17 of 32 single-group cells
showed damage *raising* the gold probability by up to 2.6 nats. Likelihood of a fixed reference answer is not
monotone in model quality. That endpoint is discarded.

This round generates. Greedy decode from the degraded prefill cache, then score what came out, with the
harness's own `score` for RULER and `bench2.score_row` for LongBench (`substring` is the instructed binary P;
`token_f1` and `difflib` are continuous and are what a monotonicity check can actually run on).

    dP = 100 · (1 − Σ_i score_cell,i / Σ_i score_identity,i)

## Phase 1 — gate, 3 items × 34 cells, before spending the main run

All three must hold on `mean_f1`, else the job stops and reports; the main run is not bought on an
unvalidated endpoint.

1. `identity` is at the **top** (ties allowed, 3 items can tie),
2. `all8_bits2` is at the **bottom**,
3. the 32 single-group cells' mean sits **strictly between** them.

Plus a harness cross-check that N7c did not have: this driver shares one prefill across all 34 cells, which
`harness.run_item` cannot do, so the gate also runs a real `harness.run_item` with `solutions/identity.py` on
the same items and requires the generated text to match the driver's identity cell **exactly**. If this
driver's decode is not the harness's decode, the gate fails.

## Phase 2 — main, 12 items × 34 cells

Only if the gate passes.

## Decision line (fixed before the run, not edited after)

Two readings, both reported:

1. **magnitude** — max/min dP across the 8 groups, on the group mean and per degradation.
2. **ordering** — the four degradations ranked per group, and the pairwise Kendall tau between groups.

| result | verdict |
|---|---|
| magnitude ratio > 3× **or** min Kendall tau < 0.5 | **PROMISING** |
| ratio 1.5–3× and ordering broadly consistent | **UNCLEAR** |
| ratio < 1.5× and tau > 0.8 | **DEAD** |

**A rotation — every group equally fragile, but to a different degradation — has ratio 1 and must not read
DEAD.** The rule above gives it PROMISING via tau < 0.5, which is what the verdict function implements. Gate
failure gives INVALID, never DEAD.

Validated on five synthetic matrices with known answers before any GPU time (0 SU): big spread with identical
ordering → PROMISING 8.0×; flat → DEAD; rotation with equal group mean (ratio 1.0, tau −0.667) → PROMISING;
rotation with spread → PROMISING; control not worst → INVALID.

## Items and cost

**Ceiling-first, not headroom-first** — this is a correction to N7b/N7c. Those took items with identity score
< 1.0 because a likelihood endpoint gives signal anywhere. A score endpoint cannot: on binary LongBench those
items sit at 0, where no degradation is measurable, and the first attempt died on exactly that (identity sum
zero, dP undefined). Damage is only visible on items identity already solves, so this is a **conditional**
measurement: among items the untouched model gets right, what does degrading group h cost?

So: the 11 LongBench dev items the identity run scores 1.0 (identity is 11.0/39 there), then RULER s16 items
the identity run solves (identity 24.20/26). 12 items = 11 LB + 1 RULER.

Cost, measured rather than guessed: 34.4 GPU-s per item for 34 cells on the N7b structure. Generation adds
decode, so the gate is budgeted 400 s and the main run 1150 s, both self-stopping with the cells in lockstep.
One submit, `--time 00:30:00`, worst case 30 SU.

## Result

Filled in after the run; nothing above was edited. See `reports/n7d.json`.
