# N7i — drop groups AND keep a row subset: can the survivors rebuild a dropped group?

ds-N7i, 2026-12-13. Branch `research/ds-latent`. **0 SU, CPU only.** Time box 40 min.
Deliverable `reports/n7i.json`.

N7h showed the cross-group reconstruction works only when all five kept groups are present at every
position — which v10's row selection does not provide. This round puts the two mechanisms together and
measures whether the joint design survives.

## Pre-registered before the run

- **Selection is v10's** (`v10.py:_select`): body = positions 4.., tail 128 forced to +inf, **one global
  top-k over every (layer, head, token)** at `KEEP = 0.18`, one mask shared by K and V. Sink 4 always present.
- **Drop {2,5,7}**, rebuild each from the survivors. Train = positions 0..8191, test = 8192..16383.
- **Variants:** `a` same-position survivors (missing → train mean); `b` per group, the nearest position where
  *that* group survived; `c` drop only (1−f_a) of the group's rows, keep f_a of its own rows as anchors,
  f_a ∈ {0.5, 0.25}, inputs = `b` design + the group's nearest own anchor.
- **Diagnostic, added because c is uninterpretable without it:** `own` = the same anchors and *no other
  groups at all*. If c ≈ own, then c measures temporal interpolation, not cross-group redundancy.
- **Verdict:** any variant R² ≥ 0.5 → PROMISING (write the GPU request); 0.3–0.5 UNCLEAR; < 0.3 DEAD.
- **Every variant reports a net ratio**, not just R²: `86.82 / (1 − share × (1 − f_a))`, with `share` the
  *measured* row share of heads {2,5,7}, not the nominal 3/8.

## Declared deviations

1. **The score is a proxy.** v10's selection score is a linear read of the hidden state (KVzap); the capture
   holds KV only. Score used here: `sqrt(|K|²+|V|²)`. Since the answer is governed by how much the 8 heads'
   kept sets overlap, the mask is **bracketed**: `shared` (overlap 1.0), `proxy` (0.80), `indep` (0.12).
   The true KVzap overlap is unmeasured and is the one number that would settle which bracket applies.
2. **λ re-selected.** Pass 1 reused λ = 1e-5 from N7h, which was chosen for a *dense* design. These designs are
   near-collinear with mostly all-zero rows, so 1e-5 left the solve unstable and pass 1 returned R² = −1e8.
   Pass 2 selects λ per (mask, variant) on positions 6144..8191 of the **train** half. Both numbers reported.
3. **Variant b's reading.** Implemented as "nearest position where *that* group survived". The other reading
   (one shared nearest position where any kept group survived) is not measured.

## Result — the mechanism is DEAD; the rule says UNCLEAR

| variant (primary mask) | R² | net ratio |
|---|---|---|
| a — same-position survivors | **0.0918** | 136.85× |
| b — nearest surviving position | **−2.1164** | 136.85× |
| c f_a=0.5 | **0.3746** | **106.24×** |
| c f_a=0.25 | **−0.3955** | 119.62× |
| **own0.5** (anchors only, no other groups) | **0.6451** | — |
| own0.25 | 0.4266 | — |

The pre-registered rule reads the best variant: **0.3746 → UNCLEAR**. On the mechanism the answer is **DEAD**,
and the `own` row is why: the anchors alone score **0.6451**, and adding the five kept-group blocks *lowers*
it to 0.3746. **Every point of c comes from temporal interpolation inside the dropped group's own head.**
The blocks are worth +0.027 in the most favourable mask and negative in the other two.

Variant a is structurally dead before any fit: only **27.4 %** of test positions have even one kept-group
input (18.4 % shared, 62.1 % indep), so at the other 73 % the predictor can only return the mean.

## The join that fails

The variants that clear R² 0.5 are the ones that keep anchors, and anchors are exactly what destroys the
ratio: c0.5 gives **106.24×**, below the **137.27×** top-three bar. a/b reach 136.85× at R² 0.09. **No point
on this curve is both.** The brief's arithmetic is reproduced exactly under the shared mask
(138.91 / 106.86 / 120.79), so the cost model is agreed — the mechanism is what fails.

## What the run did turn up

`own0.5` = **0.6451**, median 0.6576, worst layer 0.399, **0 of 36 layers below 0.3** — the only robust number
here. v10 currently drops 82 % of rows and fills them with nothing; filling them by the nearest surviving row
of the same head costs **zero extra bytes** (the mask already says where the survivors are). Whether a filled
cache beats a sparse one at the task level is unmeasured, and it may be worse — the sparsity is deliberate.
That is a different idea from the 3/8 group drop and needs its own cost model.
