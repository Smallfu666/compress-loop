# N7e — 12 items × 34 cells, one submit, the endpoint gate folded into the same run

ds-N7e, 2026-12-13. Branch `research/ds-latent`. 7.2 SU for the run, 7.2 SU held back for one rerun,
5.6 SU left unspent. Time box 75 min. Deliverable `reports/n7e.json`.

## Why the gate is in the same run

N7d ran a separate 3-item gate and it failed on a 1-item wobble (`lowrank8_h6` 0.7778 vs identity 0.7407)
while **14 of 33** single-group cells changed no token at all and **16 of 34** landed exactly on identity's
score. At n=3 the endpoint could not resolve most cells, so the failure was power, not validity. The 12-item
run costs **7.2 SU** — barely more than a 3-item gate — so the gate is evaluated on the 12-item matrix itself.

## Endpoint validation (12 items, not 3)

All three must hold on `mean_f1`, else the endpoint is reported invalid and no matrix is read:

1. `all8_bits2` is the **worst** cell.
2. `identity` is in the **top 3**. Not required to be best: a 1-item wobble at the very top is inside the
   endpoint's own resolution, which is exactly what N7d's 3-item gate could not distinguish.
3. `recon` is **clearly better than `window25`** (strictly, on the mean over the 8 groups). If rebuilding a
   group from the other 7 were no gentler than restricting it to a local window, the endpoint would not be
   ordering the degradations by severity.

Plus the harness cross-check: identity's generated text must match a real `harness.run_item` exactly, since
this driver shares one prefill across all 34 cells and `run_item` cannot.

## The two numbers that matter

**1. `recon` per group.** For each group h, `recon_dP` against the other three degradations on the same group.
The tag is the whole point:

| tag | meaning |
|---|---|
| `redundant` | `recon_dP` ≤ 2 % **and** below the least damaging of the other three: the group matters, and rebuilding it is nearly free |
| `cheap-everywhere` | `recon_dP` ≤ 2 % but so is every other degradation: the group is unimportant, which is **not** evidence of redundancy |
| `not-reconstructible` | `recon_dP` > 2 % |

That distinction is the N7 mistake in miniature — a low number is not a mechanism until it is compared
against what the same group costs under a different degradation.

Two caveats stated up front, both of which bound the claim:

- the ridge predictor is fitted **per item on the very data it reconstructs**, so it is an *oracle*: a global
  predictor stored in `assets` would do worse, making these dP values a **lower bound** on a real codec's loss;
- each group is dropped against a **full** set of the other 7. Dropping several at once is a harder, different
  test this design does not measure, so `saveable_fraction_of_kv` is an **upper bound** on what one pass could
  take.

**2. Ordering consistency.** The four degradations ranked per group, and the pairwise Kendall tau between
groups. `tau < 0.5` means the groups are not sensitive to the same things — the direct evidence for a
heterogeneous codec, and the case the magnitude ratio cannot see.

## Verdict (carried over unchanged from N7d)

| result | verdict |
|---|---|
| magnitude ratio > 3× **or** min Kendall tau < 0.5 | **PROMISING** |
| ratio 1.5–3× and ordering broadly consistent | **UNCLEAR** |
| ratio < 1.5× and tau > 0.8 | **DEAD** |

A rotation — every group equally fragile but to a different degradation — has ratio 1 and must not read DEAD;
it reads PROMISING via tau < 0.5. Gate failure gives INVALID, never DEAD.

Validated at 0 SU on four synthetic matrices with known answers: three reconstructible groups identified and
tagged `redundant` with ratio 1.23 → DEAD; a matrix where every degradation is cheap → no group tagged
redundant, gate fails on condition 3; recon worse than window25 → gate fails; rotation → tau −0.667.

## Measurement is conditional

**Ceiling-first item selection**: every item is one the untouched model already answers correctly (the 11
LongBench dev items identity scores 1.0, plus 1 RULER s16 item identity solves). Items identity fails sit at
the floor of a binary score, where no degradation is measurable — that is what killed N7d's first job. So the
result reads: *among items identity solves, what does degrading group h cost.*

## Result — GATE FAILED on the metric I registered it on. No verdict.

`reports/n7e.json`. Gate and decision line not edited.

Job 1023567, TIMEOUT at the 14-minute limit after 9 of 12 items. **14.05 SU of the 14.4 allowance**, so the
reserve is gone and there is no rerun.

### The gate failed, and the failure is mine

Pre-registered on `mean_f1`: identity ranked **12th of 34**, with 11 single-group cells above it (`window25_h6`
0.9136 vs identity 0.7738). Gate failed → no matrix read, per instruction.

But **`mean_f1` is not the instructed metric.** The instructed metric for LongBench is the harness's binary
`substring`; `token_f1` was my addition for resolution. Registering the gate on the proxy instead of the
metric is my error. Post hoc, on `substring`, all three conditions hold: identity ties for best with **9 other
cells at exactly 0 loss**, `all8_bits2` is worst at 100 %, and `recon` (8.33 %) beats `window25` (16.66 %).

Why `token_f1` fails: items were selected because identity passes the *substring* check, which on LongBench
only means the reference appears somewhere in the output — identity's `token_f1` on them ranges 0.154 to
1.000. On such items `token_f1` tracks output length, so degrading a head can raise it.

**Post hoc is not a verdict.** On the instructed metric the group-mean spread is **6.95×** (h2 38.9, h5/h6
5.6), above the 3× bar — the strongest signal in this series. It is reported as post hoc and nothing more.

### `recon`, the number that was actually wanted

| group | substring dP | token_f1 dP | other degradations, min | reading |
|---|---|---|---|---|
| **3** | **0.0** | **−12.2** | 9.8 | **redundant on both metrics — the next-try target** |
| 2 | 22.2 | −2.6 | 18.6 | metrics disagree; not established |
| 1, 5, 6 | 0.0 | ≈0 | cheap | cheap under *every* degradation → **unimportant, not redundant** |
| 0, 4, 7 | 11.1–22.2 | 2.2–30.2 | — | not reconstructible |

**Aggregate `recon` is 8.33 % on the instructed metric, not ≤2 %.** So "a head group can be rebuilt from the
other 7 for free" is **not** established in general. The claim survives only for **h3**, where both metrics
agree, and that is the group worth a try.

The `cheap-everywhere` row is the N7 mistake in miniature and the reason the tag exists: a low `recon` number
for a group that nothing damages is not redundancy.

Both bounds still apply: the predictor is a per-item oracle fit on the data it reconstructs (so these are
*lower* bounds on a real codec's loss), and each group is dropped against a full set of the other 7 (so the
saveable fraction is an *upper* bound on one pass).

### `tau`, the other number

Observed min Kendall tau **−0.667**, 4 distinct orderings — but **not reportable**. It is computed from the
`token_f1` matrix, the metric that failed validation; and on `substring` 10 of 34 cells tie at exactly 0, so
their ordering is tie-breaking, not signal. Neither reading can carry the "orderings disagree, therefore
heterogeneous codec" claim from this run.

### Budget lesson

Per-item cost varies **6×** by task: most items took 30–50 s for all 34 cells, but the two
`lb_passage_retrieval_en` items took **188.6 s and 193.4 s** because they generate a full paragraph per cell.
The 14-minute limit came from the 36 s/item mean. A per-item budget must be the worst task's cost.
