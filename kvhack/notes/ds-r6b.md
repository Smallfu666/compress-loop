# ds-r6b — K and V at different steps: the shipped 1.6/1.5 *is* the equal-marginal point, and the axis is worth ≤0.03 P

Round r6b, 2026-12-12, branch `search/ds-r1b`. Axis: at a fixed keep, should K and V use different
*steps* (not different keeps)? No GPU spent — the CPU table decides the round.

Hypothesis to test (from the brief): a V row costs 1.33× a K row and, at equal bytes, K's error is removed
faster than V's, so V should be **coarser** (larger step) and K finer. Drop-if: the equal-marginal best
combination is < 5 % better than 1.6/1.5 in MSE.

## 1. What was measured, and how

The real codec, unmodified (`kvhack/solutions/v10.py`), on `captured/generic4k.pt`, keep .12, per-head basis
`klt_v1.pt:head_all` packed as `out/r4b_kvzap12/assets.pt`, keep mask from the shipped KVzap scores
(`out/attn_kvzap_4k.pt`, 36×8×4096). K and V are separable in this codec — one shared keep mask, a per-kind
step, disjoint rANS group ids (0-24 / 25-49), no joint state — so one run yields the K point at `KVH_STEP_K`
and the V point at `KVH_STEP_V`. Bytes are the exact rANS cost of each kind's own symbol stream
(`tcoder.encode` on the dumped symbols); distortion is measured two ways (below). 9 runs, ~10 s each, 2 threads.

```
KV=$HOME/tmp/compress-hackathon-prep/kv1211/autocache-search/captured
uv run --frozen python kvhack/tools/dsr6b_kvstep.py --kv $KV/generic4k.pt \
  --assets kvhack/out/r4b_kvzap12/assets.pt --scores <r1a>/out/attn_kvzap_4k.pt \
  --keep 0.12 --normk row --pairs 1.0:1.0,1.3:1.3,1.6:1.6,2.0:2.0,2.5:2.5,1.6:1.5,1.9:1.2,2.215:1.468,1.65:1.23
uv run --frozen python kvhack/tools/dsr6b_metric.py ... --steps 1.0,1.2,1.3,1.5,1.6,1.9,2.0,2.5,1.23,1.468,1.65,2.215
python3 kvhack/tools/dsr6b_solve.py --codec ... --metric ...
```

### The rate-distortion curves at keep .12 (141 420 kept rows per kind)

| step | K bytes | V bytes | K rel_norm | V rel_norm | K rel_cent | V rel_cent |
|---|---|---|---|---|---|---|
| 1.0 | 3 270 092 | 4 918 376 | .0477 | .0661 | .0495 | .0630 |
| 1.2 | — | 4 369 264 | .0640 | .0940 | — | — |
| 1.3 | 2 681 116 | 4 131 844 | .0726 | .1094 | .0750 | .1035 |
| 1.5 | — | 3 707 086 | .0907 | .1425 | .0933 | .1341 |
| 1.6 | 2 259 564 | 3 514 966 | .1001 | .1599 | .1029 | .1502 |
| 2.0 | 1 850 350 | 2 862 016 | .1398 | .2326 | .1432 | .2183 |
| 2.5 | 1 484 198 | 2 213 784 | .1930 | .3248 | .1971 | .3076 |

`rel_norm` = relative squared error in the codec's normalised coordinates (per-head unit variance, mean
removed; dead columns count their whole y²), `rel_cent` = the same error in the original coordinates weighted
by each head's s². Both are exact for the codec's own quantiser and live-column cutoff; the codec's RoPE
inverse, centring, `_select`, basis and `BIN_LO` cutoff are imported from v10, not re-derived.

Live columns: K 99.1 / 82.0 / 65.7 at step 1.0 / 1.6 / 2.5, V 128.0 / 127.7 / 122.5 — so V pays for all 128
columns at every step and K sheds them as the step grows.

**Cost per row, measured (this replaces r2c's fitted estimate):** at 1.6/1.5 a K row costs
2 259 564 × 8 / 141 420 = **127.8 bit** and a V row 3 707 086 × 8 / 141 420 = **209.7 bit**, i.e. **V = 1.64×
K**, not 1.33× (per token-layer: 1022 vs 1677 bit, against r2c's fitted 772 / 1029). r2c's keep-split
argument used the 1.33× ratio; at 1.64× its conclusion strengthens (still under the noise floor) but the
number should be corrected wherever it is quoted.

## 2. The result: three distortion metrics, opposite verdicts, same two step pairs

Baseline is the shipped **K 1.6 / V 1.5** = 5 966 650 B (K 2 259 564 + V 3 707 086). Both candidate pairs
below were **run**, not interpolated, and are byte-neutral to 0.1 %:

| pair | bytes vs baseline | rel (v10's log) | rel_cent | rel_norm |
|---|---|---|---|---|
| **1.6 / 1.5** (shipped) | — | .16699 | **.23696** | **.24255** |
| 2.215 / 1.23 (the log metric's optimum) | +0.11 % | **.15260 (−8.61 %)** | .25937 (**+9.46 %**) | .26079 (**+7.52 %**) |
| 1.65 / 1.468 (the honest metrics' optimum) | +0.08 % | .16406 (−1.75 %) | **.23676 (−0.08 %)** | **.24187 (−0.28 %)** |

**The 8.6 % gain exists only in v10's own `KVH_LOG` metric, and that metric is the wrong one here.** Its
denominator is `Σ(x0·s + mu)²` — the per-head mean `mu`, which the codec stores exactly and which is a large
part of ‖k‖² after de-RoPE. So it divides K's quantisation error by energy that no quantiser can lose,
understating K's error by 2.5× (.0401 vs .1029 for the centred part at 1.6) and hence understating K's
marginal. Take `mu` out and the same step pair flips from −8.6 % to +9.5 %: an 18-point swing on a
denominator choice. The two metrics that do not have this artifact (`rel_cent`, `rel_norm`) both say the
shipped pair is within **0.1-0.3 %** of the equal-marginal optimum, at (K 1.65, V 1.468) — 3 % away in step.

## 3. The brief's premise has the sign backwards

Marginal |dD/dR| per bit at the shipped point, from adjacent measured points (bits = bytes × 8):

| metric | K (1.3→1.6 / 1.6→2.0) | V (1.5→1.6 / 1.6→2.0) | V/K |
|---|---|---|---|
| rel_norm | 8.14e-9 / 1.21e-8 | 1.13e-8 / 1.39e-8 | **1.39 / 1.15** |
| rel_cent | 8.28e-9 / 1.23e-8 | 1.05e-8 / 1.30e-8 | **1.27 / 1.06** |

V's marginal gain per bit is **1.06-1.39×** K's, never below. If the split were to move at all it would move
V *finer* and K *coarser* — the opposite of the hypothesis — and the measured optimum does exactly that
(1.65 / 1.468), for 0.08 %.

Why the intuition failed: at equal rows, V's *rate* is 1.64× K's but V's *distortion* is only 1.32-1.42× K's
(rel_cent .1502 vs .1029), and with D ∝ step² the marginal is proportional to D itself, so V — not K — is the
one with something left to gain per bit. The 1.33× cost ratio and the "K removes more error per byte" figure
both compare *different* distortions (V's is larger), which is exactly the comparison that does not decide a
marginal allocation. r2c's 1.47× figure is about the *keep* split (keeping a row removes ~86 % of its error
for K vs ~80 % for V, per 772 vs 1029 bit), a different axis with a different sign; both can be true.

## 4. Ceiling: the arithmetic that closes the axis

At keep .12 the total relative distortion is `(1 − keep) + keep·rel_kept` per kind. The kept rows — the only
rows a step can touch — carry:

| metric | rel_kept K / V | kept share of total distortion | best measured gain on kept | gain on total | P at 16.7-33.6 P/unit |
|---|---|---|---|---|---|
| v10 log rel | .0401 / .1269 | **1.13 %** | 8.61 % | 0.097 % | **0.016 – 0.033** |
| rel_cent | .1029 / .1341 | 1.59 % | 0.08 % | 0.0013 % | 0.0002 – 0.0004 |
| rel_norm | .1001 / .1425 | 1.63 % | 0.28 % | 0.0046 % | 0.0008 – 0.0015 |

So the best case of the whole axis, under the metric most favourable to it, is **0.03 P against the ±2.5 P
dev noise floor** — 80× under it. That is structural, not a property of this measurement: 88 % of the rows are
dropped and contribute their full energy, so no reallocation of *precision among the 12 % that are kept* can
move total distortion. The one place in the repo where a step change did cost P (KVH_TAILSTEP 0.5→1.0 = −10
MRCR) is the tail, which is 26 % of the kept rows and whose value per byte r1b already measured at 12-50× the
body's; my axis leaves TAILSTEP untouched.

## 5. Calibration caveats

- My archive at keep .12 is 6 542 921 B → **92.3×**, against the controller's 101.96× for the same config on
  the 26 dev items. The keep mask here comes from the generic4k proxy's KVzap scores, not from each dev item's
  own prefill, so the proxy capture simply compresses worse. Every number above is an internal ratio and does
  not depend on that offset.
- `rel_cent` / `rel_norm` do not apply the `KVH_NORM_K=row` per-row gain correction (it does not change the
  symbol stream — verified, identical K bytes with and without it — only K's distortion, by −2.7 %). Applying
  it flattens K's marginal by 2.7 %, moving the V/K ratio from 1.27/1.06 to 1.31/1.09. Nothing changes.
- No GPU, no dev eval, no validation/test data, no shared file touched.

## 6. Verdict

The stated drop-if **fires** under both metrics without the `mu`-dilution artifact (0.08 % and 0.28 % against
a 5 % bar). It does not fire under v10's own log metric (8.61 %), but that metric is shown above to understate
K's error by 2.5× for a reason that cannot change what the decoder can recover, and even its 8.6 % is worth
0.03 P. **Axis dead.** The shipped 1.6/1.5 is the equal-marginal split to within 3 % in step; there is nothing
to tune and nothing to spend a GPU minute on.

What I proved: the equal-marginal split is already in place, the direction the hypothesis proposed is wrong by
a factor 1.06-1.39× in the marginal, and the size of the entire axis is bounded by 0.03 P from the kept-rows'
share of total distortion. What I did not prove: that P is insensitive to step at this keep — that needs a
dev eval, and no step change in this repo has ever been measured to *raise* P. With one more hour I would
spend it on the only quantiser question that is not bounded by the 12 % share: whether the *tail* step
(TAILSTEP 0.5 → 0.75) is a cliff or a slope, since the tail is the one row class where a step change is known
to be worth ≥10 points of a downstream metric.
