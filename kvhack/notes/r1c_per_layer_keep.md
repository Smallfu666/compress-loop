# r1c — per-layer keep: the sensitivity is nearly flat, and the allocation is worth <1%

Axis: `KVH_KEEP` is one fraction for all 36 layers. If some layers tolerate 2–3% while others need 25–30%,
the same byte budget buys quality. This note measures both halves of that claim — what a layer costs to keep
and what it costs to drop — and concludes the axis is flat.

## Ceiling, written before measuring

Top-8 layers at .25 and the other 28 at .05 is an average keep of .094, so `62.49 × .20/.094 ≈ 133×` at the
quality of an all-layer .18. That requires the loss-per-byte to differ by ~5× between the best and worst
layer. If the top-8 layers carried only ~40% of the loss, the ceiling falls to 10–15% of the ratio.

## Drop-if, written before measuring

- sensitivity spread < 2× across layers → flat, the axis is dead;
- or a keep vector that holds P ≥ 95 cannot get the average keep below .15.

## What was measured

**Price of a kept row (CPU, `notes/r1c_probe.py`, `notes/r1c_layers.json`, generic4k.pt, the shipped
`head_all` KLT and steps 1.6/1.5).** A column is coded when its fitted spread clears the step
(`v10._groups`), so bytes per kept row ∝ coded columns:

| | min | max | spread |
|---|---|---|---|
| K coded columns | 50 (L0) | 111 (L35) | **2.23×** |
| V coded columns | 126 (L5) | 128 | 1.02× |

So a K row in the last layer is twice as expensive as one in layer 0. V is uniform.

**Cost of dropping a row (same run).** Fraction of a layer's KV energy removed by keep .10, rows taken in
energy order (the best case for a dropper): K 0.848–0.890 (1.05×), V 0.735–0.869 (1.18×). Row energy is
spread almost uniformly inside every layer — the top 10% of rows hold only 12–15% of the energy — so no
layer has a small set of "must-keep" tokens to protect. V per-head RMS does span 218× (0.026 at L0 to 5.59
at L33) but v10 already removes that per head, so it does not reach the allocation.

**Sensitivity (GPU, `tools/sens.py --corpus file`, 2 × 4096 tokens of public repo prose, eps 0.02/0.08,
KL per unit relative KV error, mean over 2 segments).**

| | min | max | spread | spread without L35 |
|---|---|---|---|---|
| K | 0.0124 (L35) | 0.0353 (L20) | 2.84× | 1.81× |
| V | 0.00744 (L35) | 0.0256 (L19) | 3.45× | 1.57× |

Most sensitive: L19 L15 L20 L24 L21 L17. Least: L35 L27 L26 L34 L30 L25. The ordering is a mid-depth block
(L15–L24) plus the last layer being 2–3× cheaper to damage than the rest; the individual layer-to-layer
wobble inside the block (~10%) is not separated from noise by two segments.

Two facts from the same run that bound any per-layer step idea: KL is strongly sublinear in the noise power
(median ratio 0.42 over a 4× increase in eps → KL ∝ eps^0.375), and sens.py's own high-rate report is a
clamped saving of **0.015 bits per kept coefficient** (~1%) from reallocating the step across layers.

## The allocation, and why it is worth almost nothing

Model, every term measured: `KL_l(p) ≈ s_l · f_l(p)` with `f_l(p)` the energy fraction a keep p removes,
and price `C_l = ncol_K + ncol_V`; minimise `Σ s_l f_l(p_l)` subject to `Σ C_l p_l` equal to the bytes of a
flat keep .10 (`notes/r1c_alloc.py`).

| policy | modelled KL | vs flat |
|---|---|---|
| flat .10 everywhere | 1.4312 | — |
| bang-bang, p ∈ [.02, .30] | 1.4340 | −0.2% |
| smooth optimum, p ∈ [.05, .20] (the measured range) | 1.4176 | **+0.95%** |
| smooth optimum, p ∈ [.01, .50] | 1.3876 | +3.05% (rejected: `f_l` is clamped below the smallest measured keep, so starving a layer to .01 is free in the model and is not free in reality) |

The 36-dim vector at the .95% point, price-weighted average keep .1000 (same bytes as flat .10):

```
0.067 0.050 0.100 0.050 0.050 0.050 0.050 0.050 0.050 0.137 0.050 0.050 0.050 0.050 0.050
0.200 0.100 0.200 0.122 0.200 0.200 0.200 0.100 0.132 0.200 0.050 0.050 0.050 0.050 0.200
0.050 0.200 0.100 0.200 0.100 0.050
```

Read as a block rule it is the same story: keep the mid-depth block and L29/L31/L33 higher, starve L1–L8 and
L25–L30 and L35. **Which is worth 1% of modelled KL — far below any noise floor on P — so a dev eval should
not be spent on it.**

## Verdict

Both drop-ifs fire. Excluding the last layer the sensitivity spread is 1.57–1.81×, under the 2× bar, and the
whole family of per-layer moves (keep *and* step) is worth ~1% at fixed bytes. The brief's 133× ceiling
needs a 5× loss-per-byte spread; the measured spread is 1.2× in loss per byte after price. The gap to #2 is
not in *which* layers get the rows.

## What this round leaves behind

- `KVH_KEEPV`: a per-layer keep vector, both `head` and `layer` units, validated on the CPU contract
  (`pytest tests/test_v10.py`, 10 passed) and packed
  (`out/r1c_alloc/compress.py` sha256 `a199283b…`, `assets.pt` sha256 `3164217b…`, 14.1 MiB).
- `tools/sens.py --corpus file --text <file>`: sensitivity without a dataset cache, so any proposer can
  measure offline on the GPU node.
- `notes/r1c_layers.json`: the 36-layer price/drop table, reusable by whoever attacks selection next.

## Calibration against the dev numbers, and why the 8/28 split loses

Controller's RULER dev2 16k (26 items, identity-relative P): keep .20 → 89.88, .12 → 87.19, .10 → 82.64.
Treating the loss `L(p) = 89.88 − P(p)` as spread over the 36 layers with my measured sensitivity weights
(`w_l = s_l / mean(s)`, mean 1, spread 1.6–1.8×), and reading `L` off the dev points themselves
(log-linear in 1/p, since damage accelerates as keep falls):

| policy | avg keep | predicted loss | predicted P |
|---|---|---|---|
| flat .12 | .120 | 2.69 pts | **87.19** (identity) |
| 8 mid-depth layers at .22, 28 at .09 | .118 | 7.58 pts | **82.30** |
| 8 most sensitive layers at .22, 28 at .09 | .118 | 7.57 pts | **82.31** |
| same, with the .10 point read as 85.10 instead of 82.64 (the ±2.5 noise) | .118 | 4.56 pts | ~85.3 |

So the proposal is **4.9 points worse than flat .12**, or 1.9 points worse under the most favourable reading
of the noisy .10 point — not equal to .20. The reason is arithmetic and does not depend on my sensitivity
numbers being exact:

- at keep .12 the eight protected layers are already near-undamaged, so raising them to .22 can recover at
  most `8 × 2.69/36 = 0.60` points;
- dropping the other 28 to .09 adds `28 × (10.3 − 2.69)/36 ≈ 5.9` points, because .09 sits deep in the
  convex part of the curve where each further row removed costs several times what it cost at .12.

Concentrating damage only wins if the loss is *concave* in keep or if the sensitivity contrast is larger than
the convexity. Here the dev curve is strongly convex (`L` grows ~3.5× faster per unit 1/p below .12 than
above) and the sensitivity contrast is only 1.6–1.8×, so uniform keep is the optimum; the best per-layer
deviation my model finds at avg .12 is `+0.30%` loss, i.e. **−0.06 points**. The 2.69 points cannot come
from *which* layers get the rows.

What would the split need? For 28 layers at .09 to break even against 36 at .12 the loss at .09 would have to
be within 1.29× the loss at .12 (`28·L(.09) ≤ 36·L(.12)`). Measured/extrapolated, it is 3.8× (or 1.5× in the
noise-favourable case). No sensitivity weighting closes that gap, because the protected layers are already at
almost zero loss.
