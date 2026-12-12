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

## Result — GATE FAILED, no matrix, no verdict

`reports/n7d.json`. The gate and decision line above were not edited.

Job 1023519, COMPLETED, stopped after the gate as designed. 3.3 SU for the gate, **6.6 SU for the round**
against 26.6.

| condition | held | detail |
|---|---|---|
| `all8_bits2` is worst | **yes** | 0.0333 vs identity 0.7407 — a 95.5 % drop |
| `identity` is best | **no** | `lowrank8_h6` 0.7778 > 0.7407 |
| single-group mean between | **yes** | 0.6764, strictly between |

The failing condition is one item moving on a 3-item set. **14 of 33** single-group cells changed no generated
token at all, and **16 of 34** cells land exactly on identity's `mean_f1`; at n=3 the endpoint cannot resolve
most cells, so a +0.037 wobble at the top is inside its own resolution. That is a power failure, not a sign
that damage can look like improvement.

What the gate did establish, and it is worth keeping:

- **The decode is the harness's decode.** Identity agrees with a real `harness.run_item` on **3/3** items, so
  sharing one prefill across 34 cells did not change the endpoint. This is the check N7b and N7c never had.
- **The severity ladder is coherent and in the predicted direction**: `recon` **0.3 %**, `bits2` 5.7 %,
  `lowrank8` 13.1 %, `window25` 15.6 %, all-groups **95.5 %**. `recon` being nearly free is precisely the
  redundancy result that intervention was built to test, and the control sits far away from the strongest
  single group. Unlike N7c, the endpoint is not contradicting itself.

### The budget was wrong by 3.7×

Measured: **36.0 GPU-s per item** for all 34 cells *with generation*. So the 12-item main run is **7.2 SU**,
not 26.6. The 34.4 GPU-s/item figure carried over from N7b was the right magnitude; the 12-item price was
then inflated as if generation cost 3.7× more than it does. 20.0 SU of the 26.6 is unspent.

### Recommendation

Do not run a separate 3-item gate again — **evaluate the gate on the 12-item run itself**. That run is 7.2 SU,
barely more than the gate alone, and it validates and delivers in one submit. If identity is still not the best
cell at n=12, the endpoint really is non-monotone at the top and it is discarded for 7.2 SU rather than 26.6.

Nothing below was bought: there is no 8×4 matrix and no reading of it.
