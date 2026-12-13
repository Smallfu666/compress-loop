# N7c — 8×4 head-group intervention matrix, 12 items, 8 SU

ds-N7c, 2026-12-13. Branch `research/ds-latent`. Cap 8 SU. Time box 70 min. Deliverable `reports/n7c.json`.

Follows N7b, which delivered no measurement: the 8 SU went on pipeline defects, the one completed job
returned a matrix invalid by construction, and all of those defects are fixed (`cf4538a` and earlier).
This round the self-test is run **locally** (repo CPU torch via `uv run --frozen`) and must pass before any
submit.

## What is measured

Qwen3-8B GQA: 8 KV heads × 32 layers, head_dim 128. A **group** is KV head index `h` across all layers.
Intervention applies to **prefill KV only**; decode is untouched.

| degradation | models a head that is… | group cost × bf16 |
|---|---|---|
| `window25` | local (attends to the recent 25 %) | 0.250 |
| `lowrank8` | context (rank-8 suffices) | 0.032 |
| `bits2` | compressible (2 bits enough) | 0.063 |
| `recon` | redundant (predictable from the other 7) | 1.75 per item, ~0 amortized |

34 cells: `identity`, `all8_bits2` (positive control), then each degradation × h = 0..7.

## Endpoint

`lp_i` = mean log-prob of the first ≤8 gold-answer tokens under the degraded cache. Then

    dP = 100 · (1 − Σ_i exp(lp_cell,i) / Σ_i exp(lp_identity,i))

which is the leaderboard's own relative-performance form (`P = 100·score/score_identity`), so **dP is the
percent loss in the model's probability of producing the right answer**. It is a ratio, so it stays fine
grained; the item-granularity version (first token still correct) moves in steps of 100/12 = 8.3 points and
cannot carry a ratio test, so it is reported only as corroboration.

## Decision line (fixed before the run, not edited after)

Per degradation, and on the group mean, over the 8 groups:

- max/min dP **> 3×** and the positive control clearly above every single-group dP → **PROMISING**
- **1.5–3×** → **UNCLEAR**
- **< 1.5×** → **DEAD** (no visible functional difference at this resolution)

Gates, checked before any verdict is read:

1. `all8_bits2` dP must exceed the largest single-group dP. If it does not, the measurement cannot
   separate groups at all and the verdict is **INVALID**, not DEAD.
2. The identity cell's greedy first token must agree with the committed baseline's `pred` on the items,
   or this process is not the harness.
3. Every cell must contain exactly the same 12 items (the summary refuses a non-rectangular matrix).

## The interaction, reported separately

The magnitude rule cannot see a **rotation**: every group equally fragile, but to a *different*
degradation. That has max/min = 1 and reads DEAD while being the textbook signature of needing different
codecs. So the four degradations are also **ranked per group**, and reported as: number of distinct
orderings, which degradation is worst for each group, the pairwise Kendall tau between group orderings,
and the group × degradation interaction terms.

Synthetic validation of the analysis, run before the GPU job (0 SU): a big spread with identical ranking →
PROMISING, 1 ordering; flat → DEAD; a rotation → magnitude ratio 1.0 but 4 distinct orderings; a control
weaker than the single groups → INVALID. When the magnitude verdict and the orderings disagree the report
sets `verdict.conflict`, states both, and **does not override the magnitude verdict**.

## Item set

12 items, taken from the identity-headroom ordering fixed in N7b: LongBench dev items the identity run
scores 1.0 first (identity is 11.0/39 there), then RULER s16 items below 1.0 (identity is 24.20/26, i.e.
23 items are already perfect and RULER's whole headroom is 5.1 P points of the 65-item total). With 12
items that is the 11 LongBench headroom items plus 1 RULER item. Not tuned on: the ordering uses only the
committed identity baselines, and no item's answer is inspected.

## Budget

Measured last round at 34.4 GPU-s per item across all 34 cells: 12 items ≈ 6.9 SU plus ~60 s model load.
One submit, `--time 00:08:00`, worst case 8.0 SU.

## Result — NO VERDICT. The control falsified the endpoint.

`reports/n7c.json`. The decision line above was not edited.

Job 1023401, COMPLETED, 261 s = **4.35 SU of the 8 SU cap**. Pipeline verified end to end. Two things
stopped the matrix being a measurement, and only the second one matters.

**1. Five items, not twelve.** The item count was extrapolated from a probe as `t_probe × 34 × 0.9`, but the
probe measures prefill + one cell and the prefill happens once per item, not once per cell. It asked for 5.
Fixed (the driver now targets `--items` and stops on the per-item budget check). The deeper fact is that
**12 items does not fit 8 SU anyway**: at the measured 35.8 GPU-s per item, 12 items is 430 s of work plus
~60 s of model load = 490 s against a 480 s cap. Ten or eleven items is the real capacity.

**2. The endpoint is wrong, and its own control says so.** `all8_bits2` — the most damaging cell by
construction — came out **better than the untouched cache**: dP −68.8, d_lp 1.399 with SE 0.910. And **17 of
the 32** single-group cells show the degradation *raising* the gold-answer probability, by up to 2.6 nats.
The group-mean d_lp spans −0.79 to +0.66 nats against a per-item SE of ~0.91: the entire spread is inside
one standard error at n=5.

The reading is not "add items". Teacher-forced likelihood of a fixed reference answer is **not monotone in
model quality** on LongBench — a degraded cache can put more probability on an arbitrary specific
continuation. Aggregating differently does not fix it (sum-of-exp is a one-item statistic here because
exp(lp) spans 2.2e-3 to 8.3e-5; the per-item relative loss is unbounded below). The endpoint has to be a
**decision**, not a likelihood: greedy generation and the harness's own score, or at minimum a per-item
margin between the gold answer and the best competing answer at the same forward pass.

So the 8-SU shortcut that was supposed to replace the 184 SU generation run **does not exist in this form**.
The measured price of a valid answer, with generation: 12 items × 34 cells ≈ **26.6 SU**, 26 items ≈
**71 SU**, the instructed 33-pass × 65-item design **184 SU**.

The interaction machinery is verified on four synthetic matrices with known answers (big spread with
identical ranking → PROMISING 8.0× and 1 ordering; flat → DEAD; **rotation → DEAD on magnitude but 4
orderings, min Kendall tau −0.667, conflict flagged**; control weaker than single groups → INVALID). It will
produce the number the moment the endpoint is a decision. The orderings in `out/n7c.json` today are computed
from the falsified endpoint and mean nothing.
