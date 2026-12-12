# r6a — per-coordinate step allocation (variance-adaptive quantisation): axis is dead

Preregistered drop-if: *per-coordinate RD gain < 5% at the same bits → the axis dies.*
Verdict: **dead**, and worse than dead — the only realisable version loses to simply lowering the uniform step.

## What was asked

KLT coordinates have a very different variance per coordinate (measured: sigma_max/sigma_min 6.9x to 40651x per
(layer, kind, head), AM/GM of sigma^2 1.11x to 14.9x). The classic transform-coding statement "step ∝ sigma_i"
holds for **fixed-rate** scalar quantisation. This codec is not fixed rate: `_groups` picks a rANS context per column
from `b = round(2*log2(sigma_i/step))`, so the entropy coder already spends fewer bits on low-variance columns.
The question was whether anything is left over that.

## Method (CPU only, no GPU job — the axis died before the GPU box was needed)

Coefficients exactly as v10 builds them (`sink 4` skipped, K de-RoPE, per-head centre/scale, `head_all` basis), body
rows sampled evenly over the 4092-token sequence of `captured/generic4k.pt`; `var` = `klt_v1.pt:head_all[1]`, i.e.
the same fitted table the shipped codec uses for `_groups`. All 36 layers x 2 kinds x 8 heads x 128 coords.

Rate = ideal group-conditional entropy with the Miller-Madow finite-sample correction, which is what tcoder's 12-bit
rANS reaches to within ~0.1%.  MSE counts the columns the code mask drops (they reconstruct to 0).

| arm | step | contexts |
|---|---|---|
| A uniform | one step per kind (1.6 K / 1.5 V), as shipped | 50 variance bins, as shipped |
| B sigma | `step_i ∝ sigma_i`, one global scale bisected to match A's bits | 1 (all columns share b) |
| C optimal | per-column step from a 16-point grid (0.15 … 8.0, plus "drop"), Lagrangian `min ΣD_i s.t. ΣH_i = R_A` | see below |

Arm C is the **ceiling of the whole axis**: no per-coordinate step assignment can beat it.

## Result 1 — `step ∝ sigma_i` (arm B) is a disaster, not a win

Equal rate (ratio 1.0000), `rows=1024`, full 36 layers:

| arm | bits/value | MSE | RMSE |
|---|---|---|---|
| A uniform | 1.14472 | **0.16201** | 0.40250 |
| B sigma | 1.14472 | 0.35058 | 0.59210 |

**2.16x worse MSE at the same rate.** This is what the theory predicts: under entropy-coded scalar quantisation the
optimum is reverse water-filling, i.e. *constant distortion* per coordinate — which a uniform step already gives
(`D_i = Δ²/12` for every coded column). Scaling the step by sigma_i makes D_i ∝ sigma_i² and costs exactly the
AM/GM ratio of sigma² (1.11–14.9x here). The fixed-rate intuition does not transfer to a codec that entropy-codes.

## Result 2 — the axis ceiling (arm C) looks like +8%, and it is a mirage

Held out: even body rows fit each column's (H, D) curve and choose the step, odd rows measure rate and MSE.

| arm | bits/value | MSE | vs A |
|---|---|---|---|
| A uniform | 1.14454 | 0.16184 | — |
| C optimal, ideal **per-column** coder (73,728 contexts) | 1.14543 | **0.14881** | **+8.05% MSE** |

That clears the 5% drop-if. It should not be believed, because arm C was handed a coder it cannot have. Same
allocation, same held-out rows, rate re-measured under the context budgets a real codec can build:

| context model for arm C | bits/value | vs A |
|---|---|---|
| per column (73,728) — not implementable | 1.14543 | +0.08% |
| chosen step index (16) | 1.22236 | **+6.80%** |
| variance bin × step index (400) | 1.22218 | **+6.79%** |

Per-column steps destroy the thing that makes the coder work. With one step per kind, columns cluster by `sigma_i/Δ`
into 50 tight contexts — that *is* `_groups`. With `step_i ≈ c·sigma_i`, every column has the same `sigma_i/step_i`,
so the variance information that separated the contexts is gone, and the pooled marginal costs 6.8%.

So spend the same 6.8% on a uniformly smaller step instead (arm A's own held-out RD curve, odd rows):

| uniform step scale | bits/value | MSE |
|---|---|---|
| 1.00 | 1.14454 | 0.16184 |
| 0.90 | 1.26406 | 0.13513 |
| 0.82 | 1.37145 | 0.11471 |
| 0.75 | 1.47608 | 0.09774 |

Uniform at arm C's realisable rate (1.22218 bits) gives MSE **0.14449**; arm C gives 0.14881. **Uniform is 2.90%
better at the same realisable rate.** The axis is dead, not merely unprofitable.

## What this settles, and what it does not

Settled (do not re-open):
- `step ∝ sigma_i` / per-coordinate bit allocation under entropy coding: reverse water-filling already holds, so the
  uniform step is the right allocation and per-coordinate steps are 2.16x worse.
- The 50-group variance-bin context is not a limitation to be removed by making steps per-column: the two are
  substitutes, and the shipped choice is the better one.

Not settled (and not this axis):
- **Non-Gaussian marginal shape.** C's per-column ceiling beating uniform by 8% is mostly it exploiting that the
  coefficient marginals are heavy-tailed, not that their variances differ. A *per-value* (companded) step — one
  quantiser, non-uniform levels, same single context family — is the version of this that keeps the grouping. That
  is where the 8% might actually be reachable.
- I did not model `KVH_ROWNORM` / `KVH_NORM_K=row` (per-row gain, coded separately) or the KVzap row selection; the
  study uses all body rows. Both make rows more homogeneous, which if anything shrinks the per-coordinate spread
  further, i.e. it is conservative for this verdict.
- Contexts: 400 groups cost more table bytes than 50. Not measured here; it does not change the verdict, because
  the winning option (uniform step) needs no new groups at all.

## Commands

```
.venv/bin/python kvhack/notes/r6a_probe.py   --rows 1024 --grid 16 --out /tmp/r6a_rows1024.json
.venv/bin/python kvhack/notes/r6a_holdout.py --rows 2048 --grid 16 --out /tmp/r6a_holdout3.json
```
Raw output: `$HOME/kv-search/ds/reports/r6a_artifacts/`.

## If there were one more hour

Build the companded quantiser (LM4 already sits unused in `v10.py` for exactly this shape): one non-uniform level set
per kind, same 50 variance-bin contexts, so the grouping survives. Ceiling from this data: ~0.056 bits/value
(=4.9% rate) if the whole 8% is reachable, i.e. roughly 102x → ~107x at the same P. That is a real lever; per-coordinate
steps are not.
