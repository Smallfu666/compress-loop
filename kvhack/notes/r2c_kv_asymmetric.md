# r2c — K/V asymmetric keep: the slope ratio is real (1.47×), the reachable gain is not

Axis: `KVH_KEEP` spends the same fraction on K and V. r1b measured that at equal bytes K's error falls 8.75%
while V's falls 5.47%, so the budget may belong more on K. This round measures the two marginal slopes and
the best split at equal bytes.

## Ceiling and drop-if, written before measuring

- Ceiling: at equal bytes, an asymmetric split buys `Δloss = (m_K − m_V) · Δbytes` where `m` is the marginal
  loss per byte. If K is 2× steeper, moving 20% of V's budget to K is worth ~1–2% of the total distortion,
  which after the dev calibration (16.7 P points per unit model loss at keep .12, from #79's .20/.12 points)
  is ~0.3 P — i.e. the axis is only interesting if the slope ratio is well above 1.5×.
- Drop-if (from the brief): K/V marginal distortion slope differs by less than 1.3× → no room.

## Measurements (all CPU, `notes/r1c_layers.json` + `out/sens_r1c.pt`, no new GPU)

**Distortion at keep .12, in the codec's normalized coordinates** (per-head mean and RMS removed, which is
what v10 codes; the dropped fraction is the share of centered energy a keep p removes, rows taken in energy
order — the best case for a dropper):

| | dropped energy at .12 | local slope \|df/dp\| | price of one kept row |
|---|---|---|---|
| K | 0.822–0.869 (mean .856) | 1.13 | 772 bits (743 of 128·8 columns coded) |
| V | 0.701–0.845 (mean .799) | 1.35 | 1029 bits (all columns coded) |

Price here is the sum over coded columns of the quantiser's model entropy, `2·log2(spread/step)`, from the
fitted `head_all` spreads at steps 1.6/1.5 — so it carries both the column count and the symbol width. A V
row costs **1.33×** a K row.

**Sensitivity** (r1c, KL per unit relative KV error, mean over 36 layers): K 0.0261, V 0.0205 → K **1.27×**.

**Marginal loss per byte** at keep .12: K `0.0261 × 1.13 / 772 = 3.83e-5`, V `0.0205 × 1.35 / 1029 =
2.69e-5` → **K/V = 1.47×** (1.53× if the crude column count is used instead of the entropy price). Stable
across operating points and *shrinking* as keep falls: 1.53× at .20, 1.51× at .15, 1.47× at .12, 1.45× at .10.

So the brief's drop-if does **not** fire: the slopes differ by ~1.5×, and the direction agrees with r1b — K
deserves more bytes than V. Two independent measurements, same sign.

## What that is worth at equal bytes (the part that decides it)

Solving the split at the byte budget of a symmetric keep .12:

| split | K | V | modelled loss vs symmetric .12 |
|---|---|---|---|
| brief's shape | .13 | .112 | −0.21% |
| | .14 | .105 | −0.42% |
| | .15 | .097 | −0.63% |
| | .16 | .090 | −0.82% |
| model optimum | .20 | .060 | −1.44% |

Converted with the r1c calibration (16.7 P per unit model loss at .12): **−0.04 to −0.24 P points**, against a
dev noise floor of ±2.5 P (#79's own .15 point sits 2.5 P *below* its .12 point, which is the noise showing).
The best split is also at the edge of the measured keep range, so it is the least trustworthy end.

## Why I am not building it

1. **Magnitude.** 0.1–0.25 P at equal bytes is an order of magnitude under the noise floor, and the ratio
   shrinks as keep falls, so there is no structural reason it grows into something measurable.
2. **The implementable mechanism is worse than the one I modelled.** v10 returns one mask per layer and the
   harness applies it to K and V together, so an asymmetric budget has to keep the union of both row sets and
   fill the uncoded side with the per-head mean. That is not eviction: a mean *key* still collects attention
   weight from the query and then injects a mean *value*, where an evicted position collects nothing. My
   energy-fraction model scores the mean-fill as an ordinary dropped row, so it *understates* the damage. The
   alternative (two masks) is a harness change for a 0.2 P effect.
3. **Budget.** A 10-minute dsrun costs 10 SU out of ~365 for a result the dev slice cannot resolve. The CPU
   measurement is the round's product.

## Verdict

The asymmetry is real and points the right way — K is worth ~1.5× more loss per byte than V — but it is worth
at most ~0.25 P at the byte budget of keep .12, inside the measurement noise, and the only mechanism that fits
the current format actively changes the failure mode. **Drop**, with the fact recorded: the K/V question is
answered, the answer is "yes but too small to see".

What this leaves behind for whoever picks up the keep line: the same table says the *cheap* bytes are K's
columns below the step cutoff in layers 0–24 (50–85 coded columns against V's 128 everywhere), so if anyone
ever needs a per-column budget rather than a per-row one, that is where the slack is.
