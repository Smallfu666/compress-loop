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

## Result

Filled in after the run; nothing above was edited. See `reports/n7c.json`.
