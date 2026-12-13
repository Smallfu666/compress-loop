# N7h — can a fixed matrix rebuild a dropped KV head group? (CPU, 0 SU)

ds-N7h, 2026-12-13. Branch `research/ds-latent`. **0 SU, CPU only.** Time box 45 min.
Deliverable `reports/n7h.json`. Gates the 12 SU N7g GPU submit.

## Why this exists

Every earlier `recon` cell fitted its ridge predictor **per item, on the item it then reconstructs**. Two
consequences, both in the wrong direction for a codec:

1. the reported loss is a **lower bound** — a real codec's predictor is fitted elsewhere;
2. with two groups dropped the predictor costs **1.5×** the bytes of the groups themselves, so `recon` was
   never a compression.

A predictor that is **fixed and shared** is not paid for per item. Put it in `assets.pt` and it costs the
archive nothing:

    x_g  ~=  W_g . [kept groups]          x_g in R^128

- 8 groups kept (drop 1): `W_g` is `128 x 896`, 72 matrices = 8.26 M params = **8.26 MB int8**
- 5 groups kept (drop 3): `W_g` is `128 x 640`, 72 matrices = 5.90 M params = **5.90 MB int8**

So the question this round answers is the one N7g would otherwise spend 12 SU on: **is a fixed matrix good
enough that dropping 3 of 8 groups is not just losing information?**

## Data and split (fixed before the run)

`generic16k.pt`, sha256 `c099052b4c2b5603ae3d697e8045414367840466abfd5d3370d09491a05600af`, public WikiText
calibration text. 36 layers x (K, V) x 8 head groups x 16384 positions x 128 dims, bf16.

- **train = positions 0 … 8191** (the fit sees only these)
- **test = positions 8192 … 16383** (every number reported comes from these)
- per `(layer, kind)` the predictor is fit on the train positions only. No test position, and no other
  item, ever enters a fit. Nothing is fitted per item.

## The predictor, and the two baselines

For a dropped group `g` with kept set `S`:

| id | predictor | parameters |
|---|---|---|
| `ridge` | `W_g` = ridge of `x_g` on the kept groups at the **same position**, columns standardised, `lambda = 1e-3 n` | 128 x 128|S| |
| `eqmean` | the equal-weight mean of the kept groups, per dim — **no fitted parameter at all** | 0 |
| `eqaffine` | `eqmean` then a per-dim scale and offset fitted on train | 2 x 128 |
| `mean` | the train mean of `x_g` | 128 |

`mean` is the reference point of the metric, so it scores **exactly 0** by construction and is reported only
as a numerical check.

    R2(g) = 1 - SSE(g) / ||x_g - mu_g||^2      on test, mu_g = train mean

`1 - R2` is therefore the **residual error as a fraction of the mean-only error**, which is the quantity a
codec pays for: `R2 = 0.5` means the residual is half the size of "code the value minus its mean".

## The arms

| arm | dropped set | groups kept |
|---|---|---|
| **A** | **{2, 5, 7}** | 5 |
| **B** | {1,5,7}, {2,4,7}, {2,5,6} | 5 |
| **C** | two random triples, `random.Random("n7g-control").sample` over the 56, fixed by N7g's prereg | 5 |

Two variants of every cell, because they mean different things:

- **`real`** — `g` is rebuilt from the **5 kept groups only**. This is what a codec can actually do when 3
  groups are gone. **This is the headline number.**
- **`ub7`** — `g` is rebuilt from the other **7** groups. Not achievable when 3 are dropped (two of those 7
  are themselves dropped); reported as an **upper bound** and to compare with N7e/N7f's oracle cells.

`ub7` for a single dropped group is the honest ceiling of the whole idea. If `ub7` is bad, nothing else can
be good.

## Decision line (fixed, not edited after)

Read `real` for A's three groups {2, 5, 7}, per group, on test:

- **PROMISING** — residual error falls by **> 50 %** vs `mean` (i.e. `R2 > 0.50`) on **all three** of 2, 5, 7.
  Then a fixed matrix carries most of what is dropped and N7g's GPU submit is worth making.
- **UNCLEAR** — 30–50 % (`R2` in `[0.30, 0.50]`) on the worst of the three.
- **DEAD** — < 30 % (`R2 < 0.30`) on the worst of the three: a fixed matrix cannot rebuild the group, so
  dropping it really is throwing the information away.

Additional, reported but not decisive:

- **per-layer spread** — the mean is not the answer; if the worst layers are much worse, a codec must keep
  those layers' groups, and the 37.5 % saving is not real.
- **int8 W** — the same fit with `W` quantised to int8 per output row (that is what makes it free). If int8
  costs more than 0.02 `R2` the byte model needs re-doing.
- **`lambda` sensitivity** — `lambda` in {1e-4, 1e-3, 1e-2, 1e-1}·n. `1e-3` is the registered primary;
  the rest is reported to show the verdict is not a `lambda` accident. Nothing is selected on test.
- **all 56 triples** — the full triple sweep, so "is {2,5,7} special" is answerable at the same cost.

## Ratio arithmetic to be checked, not assumed

    86.82 / (1 - 0.375) = 138.91x

Three things have to be true for that number, and each is checked in the report:

1. **the 3/8 of the archive is really gone** — dropping a head group removes its kept rows, and v10's
   selection gives each head its own row count, so 37.5 % is the *nominal* figure, not a measured one;
2. **`W` does not enter the archive** — `assets.pt` is allowed up to 100 MiB and currently holds ~14.7 MiB,
   so 5.90 MB fits; but "fits" and "is free" are different claims and the second needs the score formula;
3. **the dropped groups need no per-row metadata** — a mask row, a step, a group id for rows that no longer
   exist would eat the saving.

If any of the three fails the ratio is not 138.91 and the route has to be re-priced.

---

# Result — PROMISING on the aggregate, NOT SAFE as a uniform drop

`reports/n7h.json`. Arms, split and decision line above unchanged. **0 SU, CPU only**, ~15 min of compute.

| arm A, `real` (5 kept), α = 1e-5 | R² | residual vs mean |
|---|---|---|
| group 2 | **0.5445** | −54.5 % |
| group 5 | **0.5326** | −53.3 % |
| group 7 | **0.5586** | −55.9 % |

All three clear 0.50, so the pre-registered rule returns **PROMISING**.

## But the verdict flips on λ, and the prereg's own sensitivity check is what exposed it

| λ (× n) | test R², arm A |
|---|---|
| 1e-4 | 0.5121 |
| **1e-3 (registered primary)** | **0.2953 → DEAD** |
| 1e-2 | 0.0690 |
| 1e-1 | 0.0083 |

The registered primary was **100× over-regularised**. λ chosen on train data only — twice, by two
protocols, an *adjacent* holdout (0–6143 / 6144–8191) and a **gap** holdout (0–4095 → 6144–8191, which
removes the "neighbouring positions are easy" objection) — is **1e-5 both times**. So 0.53–0.56 is the
defensible number and 0.29 is the artefact of a bad guess. Nothing in the selection touched test.

Instrument checks: mean predictor R² = 0.0 exactly, self-given predictor R² = 1.0 exactly, and the Gram SSE
matches a brute-force reconstruction on layer 17 to 7 significant digits. Two real bugs were caught by those
checks before any arm was read (the y² term needed a **trace**, not a block sum; the target scale vector was
aliased to the feature scale vector).

## The per-layer answer is no

The aggregate hides the distribution, and the distribution is the finding:

- **K 0.458, V 0.633** — K is much worse.
- worst cell **−0.114** (layer 5, K, group 2): worse than coding the mean.
- **25 of 36 layers** have at least one (kind, group) cell below 0.40; 27 below 0.45.

So "drop {2,5,7} in all 36 layers" is **not** supported. A per-layer, per-kind decision is what the data
supports, and that shrinks the 37.5 %.

## What is *not* special: the group choice

All 56 triples span **0.2876–0.3025** at the registered λ — 0.015 wide. `A_257` ranks **37 of 56**. Every
triple costs the same, which reproduces N7f's own control arm and kills the "hunt for the right three
groups" route. The useful reading is the opposite one: it does not matter *which* three go.

Baselines at the selected λ: equal-weight mean of the kept groups **−0.86** (worse than the group's own
mean — cross-group averaging carries nothing); that mean plus a free per-dim scale and offset **0.124**. So
the ridge's 0.54 is real multivariate structure, not a rescaled average. int8 W costs **0.001** R² — the
matrix is genuinely free.

## The two accounting claims, checked

1. **W is free in the ratio — verified.** `harness.py:158` sets `nbytes = buf.tell()` of the blob that
   `compress()` returns; the ratio at line 261 is `sum(orig)/sum(nbytes)`. `assets.pt` is a file the codec
   reads and never part of the blob. 5.90 MB of int8 W + 0.30 MB means + 0.04 MB scales = **6.24 MB**
   against a 100 MiB cap and ~14.7 MiB in use. Fits with 4.8× headroom.
2. **The 37.5 % is really gone — NOT verified, and this is the blocking question.** v10 selects rows per
   `(layer, head, token)` with one global top-k, so per-head counts are unequal (3/8 is nominal). Worse: the
   86.82 ratio implies a keep fraction of only a few percent, so at a given position **the 5 kept groups are
   mostly absent**. The 0.545 above assumes all five are present at every position. It is an **upper bound**
   on a row-sparse codec, and a codec that both drops groups and keeps ~5 % of rows must rebuild the dropped
   group from almost nothing — or from the position axis, which this test does not measure.

## Verdict on the GPU request

**No 12 SU request written.** The aggregate clears the bar, but (1) the uniform drop is contradicted by 25 of
36 layers, and (2) the predictor's inputs are absent at most positions once row selection is on, which this
test cannot price. The cheap next step is a **CPU** test of the joint design — drop groups *and* keep a row
subset, rebuild from the survivors — not a GPU submit. If that still holds R² ≥ 0.5, 138.91× is real and n7g
is worth 12 SU.
