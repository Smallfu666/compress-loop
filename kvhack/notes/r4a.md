# r4a — per-item adaptive keep (issue #22): the gate fails, and the arithmetic says it cannot pay

Preregistered intent: pick each item's keep from the item's own context, no question. Signals allowed: KVzap score
concentration, attention-mass distribution, context length. Gate before any GPU: Spearman(concentration, oracle keep
needed) must be ≥ 0.3, else report back. **No GPU job was run; the gate failed.** Two CPU scripts, ~12 s total:

```
.venv/bin/python kvhack/notes/r4a_cpu.py     # features vs oracle keep, 3 granularities
.venv/bin/python kvhack/notes/r4a_floor.py   # water-filling at equal mean keep, variance decomposition
```

Data: `out/attn_kvzap_16k.pt`, `out/attn_kvzap_4k.pt` (`{kvzap, mass}` [36,8,n], one generic prose context each,
1024 strided queries). Body = tokens `[4 : n-128]`, sinks and forced tail excluded. No eval data read.

Oracle keep is defined the way the codec spends: pool all 288 (layer, head) cells inside a unit, rank by KVzap
exactly like v10's global head-unit top-KEEP, and take the least keep whose ranking covers `C` of that unit's own
mass. `C` = the median coverage at keep .12, i.e. the equalisation target.

## 1. The item-level signal does not exist

Pseudo-item = a token span pooled over all 288 cells (this is the real selector's geometry). Spearman(feature, k*):

| feature (free: KVzap scores only) | 16k, span 512, n=31 | 16k, span 1024 | 4k, span 512 |
|---|---|---|---|
| softmax top-1 % mass of score | +0.089 | +0.025 | −0.250 |
| score entropy | −0.181 | +0.154 | +0.321 |
| skew | +0.162 | +0.039 | −0.143 |
| frac above mean | −0.206 | +0.011 | +0.393 |
| score std | +0.037 | −0.461 | −0.321 |
| *mass gini (needs q,k)* | *+0.668* | *+0.461* | *+0.321* |
| *mass top-1 % (needs q,k)* | *+0.552* | *+0.361* | *+0.214* |

Every free feature is **|ρ| ≤ 0.21 on the largest item-level sample and its sign flips between span sizes**: noise.
Only the mass features work, and they are near-tautological with the target (both are functionals of the same mass
vector). The gate is < 0.3 for every free signal → **axis as specified fails its own drop-if.**

## 2. There is almost no between-document variance to key on

Pooled over the whole context (exactly what the codec ranks), mass coverage at fixed keep:

| keep | 16k doc | first 4k of the 16k doc | 4k doc |
|---|---|---|---|
| .05 | 0.059 | 0.056 | 0.058 |
| .12 | **0.147** | **0.137** | **0.146** |
| .20 | 0.250 | 0.249 | 0.262 |
| .50 | 0.682 | 0.768 | 0.690 |

Two different texts and a length-matched truncation agree to ≤ 0.010 coverage (≤ 7 % relative). Meanwhile the same
keep .12 reads 94.58 P on r8 and 83.62 P on s16. **The statistic a per-item controller would key on is nearly
constant across documents, so the controller would emit a nearly constant keep** — it cannot be what rescues the
collapsing slice. Length is neutral on this statistic too (.147 at 16k vs .146 at 4k).

## 3. The equalising allocation never saves bytes

Bringing every unit to the median coverage is *more* expensive than the fixed keep, because the coverage curve is
concave: oracle per-item keep mean **.143 vs .120 fixed (+19 % keep)** on span 512, max .30. To do the same with a
fixed keep you would need .30 (2.50× of .12) — so adaptivity buys **2.50/1.19 = 2.1× ratio** *relative to the fixed
keep that achieves the same floor*. That is issue #22's 1.9× reproduced at a different granularity, and it is a
consistency check. The premise "most items need .05, a few need .25, and a .10 average preserves P95" fails on this
proxy — the mean goes **up**, never down.

## 4. Where the variance actually is: (layer, head), not the item

Coverage at keep .12 per cell: 16k 0.042 … 0.886 (median .233); 4k 0.056 … 0.795 (median .247).
Variance decomposition (16k): between-layer **30 %**, between-head **4 %**, within-cell **66 %**.

Water-filling at the *same* mean keep .12 (so the same ratio, ~104×):

| granularity | fixed floor | adaptive floor at mean .12 | lift | max keep |
|---|---|---|---|---|
| per cell (288) | 0.042 | **0.219** | **5.2×** | .47 |
| per (layer, span 512) | — | 0.160 | — | .48 |
| per layer (36) | 0.087 | 0.153 | 1.8× | .20 |
| per span 512 (31) | 0.058 | 0.146 | 2.5× | .22 |

So the *only* sizing change with real headroom is per-(layer, head) — K0's open item #3, one level below my brief.

## 5. But the free signal cannot realise it either

Per-cell allocation `keep_c ∝ 1 ± b·z_c` rescaled to mean .12 exactly, best of b ∈ {.25 … 3}, floor-clamped:

| feature | 16k p10 lift | 16k floor lift | 4k p10 lift | 4k floor lift |
|---|---|---|---|---|
| softmax top-1 % of score | 15 % | 1 % | 14 % | 8 % |
| score entropy | 17 % | 1 % | 14 % | 8 % |

14–17 % of the oracle p10 lift. ρ ≈ .54 is real but the effect size per unit of feature is small against the spread,
and the extreme cell (cov12 = .042) is invisible to the feature. A monotone fit instead of a linear map would raise
this, but not to the ≥ 50 % that would justify a codec change.

## What this does not establish, and the standing objection

Coverage is not quality. Keep .20 keeps only **25 %** of the mass and reads P 97.82, so the absolute level of mass
coverage does not track score; nothing here shows that *equalising* coverage reduces score loss. r3a's dead axis
(attention mass as a ranker, P 19.21) is about ranking and does not condemn sizing, but it is not support either.
Every number above is conditional on a link I could not test without eval data.

## Verdict

Drop the axis as specified: the item-level signal is noise (|ρ| ≤ 0.21, sign-unstable) and the between-document
variance is ~7 % relative while the eval slices differ by 11 P. Do not spend the GPU job. If the sizing idea is to
continue at all it is per-cell, needs a signal stronger than score concentration, and must first answer whether
coverage predicts score at all.
