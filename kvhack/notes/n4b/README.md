# N4b — is there a parameter-efficient nonlinear decoder that beats linear at equal assets?

ds-N4b, 2026-12-13. CPU only, 2 threads, 0 GPU, **0 SU**, ~13 min of compute.
Worktree `$HOME/compress-loop-worktrees/ds-latent` (branch `research/ds-latent`).
The original report, `reports/n4b.json`, is absent from this snapshot.

## Verdict: **DEAD**

At every assets budget from 0.25 MB to 1.5 MB per block, the best nonlinear decoder is **worse** than the best
linear decoder that fits the same bytes. The best nonlinear arm spends **1.501 MB to buy what linear rank 264
(0.258 MB) buys** (5.82× assets multiplier). And the reason is structural, measured not argued: **100 MiB / 72 blocks =
1.457 MB per block, and a full-rank int8 linear decoder is 1.049 MB per block (72 MiB for all 72) with residual
0.0000.** The linear decoder can be *exact* inside the cap. Assets are not the binding constraint — the latent
dimension is, because it sets the stream cost.

## What N4 was right and wrong about

Right: dense MLP is not cost-effective. **Reproduced with a closed-form fit** (least squares on random features
with a ridge chosen on val), so it is not an SGD artifact — the factorised family's *best possible* fit at
1.409 MB (5.5× the anchor) is still worse than the 0.25 MB anchor.

Wrong: it did not show that the nonlinear gain is absent. It is present, and it is where the 10–25% claim says —
**but only in the low-rank regime**:

| rank | nonlinear (random features, sq, K=1024) | linear at the same rank | rank-equivalent | assets multiplier |
|---|---|---|---|---|
| 64 | 0.2737 (1.13 MB) | 0.2985 (65 KB) | ~81 (**1.27×**) | **14.2×** |
| 256 | 0.1306 (0.58 MB) | 0.1317 (0.26 MB) | ~258 (1.01×) | 2.2× |
| 512 | 0.0538 (2.05 MB) | 0.0537 (0.52 MB) | ~512 (1.00×) | 3.9× |

The 1.26× at rank 64 is the same phenomenon as the 1.19–1.88× the reviewer quoted; it decays to 1.01× by rank
256. **The deployed codec needs rank ≥ 128** (V still sits at 0.33 residual there), so the gain is already gone at
the operating point that matters. That is the reconciliation, and it is the useful part of this report.

## Coordinates and the anchor

`captured/generic16k.pt`, body rows `4..16256` (16252), split **8192 / 4096 / 3964**. K de-RoPE'd with the
codec's own inverse rope, V raw; one mean + one RMS per (layer, kind) block; block = 8 heads × 128 dims = 1024.
Metric: relative residual **energy** `||x−x̂||²/||x||²`, mean over six blocks (layers 0/18/35 × K/V).

The brief's anchor is L18K rank-256 = **0.0419**. Measured here on the same block: **0.0462 val / 0.0452 test**.
The 10% gap is the split and normalisation, and it goes the *safe* way — my anchor is slightly worse than the
brief's, so the nonlinear arms are not being flattered. Six-block mean anchor: **0.1317 val / 0.1513 test**.

## The per-MB table (the point of the exercise)

`residual_drop_per_MB = (anchor − arm) / MB`; negative means the arm is worse than the anchor *and* costs more.

| family | arm | MB | val | drop/MB | rank-equiv | ×assets |
|---|---|---|---|---|---|---|
| linear int8 | rank 256 (anchor) | 0.250 | 0.1317 | 0.00 | 256 | 1.00 |
| linear int8 | rank 512 | 0.500 | 0.0537 | +0.16 | 512 | 1.00 |
| linear int8 | rank 1024 | 1.000 | **0.0000** | +0.13 | 1024 | 1.00 |
| **linear 4-bit g32** | rank 256 | 0.140 | 0.1413 | −0.07 | 238 | **0.59** |
| **linear 4-bit g32** | rank 512 | 0.281 | 0.0640 | +0.24 | 462 | **0.61** |
| nonlinear MLP corr. | h=204 | 0.499 | 0.1297 | +0.00 | 261 | **1.96** |  *vs linear rank 512 at 0.500 MB = 0.0537, i.e. 2.4x better*
| nonlinear MLP corr. | h=512 | 0.876 | 0.1288 | +0.00 | 263 | **3.42** |
| nonlinear MLP corr. | h=1024 | 1.501 | 0.1281 | +0.00 | 264 | **5.82** |
| nonlinear RF | sq K=256 | 0.564 | 0.1306 | +0.00 | 258 | 2.23 |
| nonlinear factorised | tanh h=1024 | 1.376 | 0.1604 | −0.02 | 201 | **7.00** |
| nonlinear per-coord φ | sgnsqrt | 0.251 | 0.1849 | −0.21 | 165 | 1.56 |

Reading: **every nonlinear arm converts bytes into residual at 1.3–7× the price of a linear rank.** The 4-bit row
is the only place where the *same* bytes buy more residual — and it is linear.

## Fixed latent rank: the only place a nonlinear decoder could win

Same latent rank 256 for every arm, so the stream cost is identical and only the decoder changes. Held-out test,
per block, relative change vs linear:

| | L0K | L0V | L18K | L18V | L35K | L35V | mean |
|---|---|---|---|---|---|---|---|
| MLP corr. h=204 | −3.1% | −3.1% | +2.6% | +1.2% | +0.8% | +0.2% | **−0.2%** |
| MLP corr. h=1024 | −13.7% | −11.5% | +8.5% | +8.6% | +2.8% | +3.1% | **−0.4%** |

So the nonlinearity is **real on layer 0** (3–14% held-out, larger than the noise between val and test) and absent
or negative on layers 18 and 35. Layer 0 is 2 of 72 blocks and its residual is the smallest of the three layers
(0.030 vs 0.046 vs 0.081), so the aggregate is −0.2…−0.4%, i.e. nothing. On the layers that dominate the residual
the nonlinear arm is *worse*, which is what kills the idea for the codec even where the mechanism is real.

## The four candidates, each measured

| candidate | verdict | the measurement that decides it |
|---|---|---|
| **weight sharing across layers** | DEAD | one trunk for 36 layers at rank 256: K 0.3031 vs per-layer 0.0639 (**4.7×**), V 0.5842 vs 0.1937 (3.0×); at rank 512 still 1.9× / 1.7×. The per-block bytes it saves are worthless because assets are not binding |
| **factorized decoder `W=U·V`** | DEAD | at the anchor's rank 256 and d=1024 the factorisation is cheaper only for inner width r < 205, so it **adds** parameters. Measured: closed-form optimum at 1.409 MB is 0.1604, worse than the 0.25 MB anchor |
| **4-bit decoder weights** | VARIANT (works, but linear) | group-32 scale, real packed form: at equal bytes 4-bit rank 2r beats int8 rank r by **34–51%** (0.1413 vs 0.2143 at 0.14 MB; 0.0640 vs 0.1317 at 0.28 MB). It re-prices the *anchor* to 56% of its bytes. It buys no nonlinearity and cannot, since nonlinear arms are 2–6× dearer per unit of residual |
| **shared trunk + rank-4 adapter** | DEAD | the adapter is 4 KB/block and the trunk is shared, so the assets are nearly free — but the sharing penalty (1.7–4.7×) is charged *before* the adapter pays anything back, and the adapter is linear, so it is a rank-4 correction on a basis already 1.9× worse than the per-layer one at the same rank |

## Why this is not "the dense MLP again"

1. The dense-MLP result is reproduced **in closed form** (LSQ + val ridge): the family's best possible fit is worse
   than the anchor at 5.5× the bytes.
2. The nonlinearity was applied as a **correction on top of the linear optimum**, so it can never do worse
   in-sample; the MLP was initialised with a non-zero gradient (the first attempt had `A=0, C=0` and a dead
   gradient — that arm is discarded, not reported), early-stopped on val and reported on an untouched test split.
3. Each of the four named structures is measured, not argued.
4. The ceiling is measured: full-rank linear residual 0.0000 in 72 of the 100 MiB.

## Limitations

* Six blocks of 72. Layer 0 could be special; layers 18 and 35 are the ones that dominate the residual, so the
  aggregate cannot flip.
* The mean mixes K (easy, 0.052 at rank 256) and V (hard, 0.211); the sign is the same in both.
* Families tested: random features, per-coordinate φ, factorised MLP, sharing — i.e. the brief's four plus the
  natural closed-form ones. A vector-quantised or per-token adaptive decoder is a **different latent**, hence a
  stream-side change, and is outside this question.
* No P was measured. This is a decoder-residual study at fixed latent rank; it says nothing about P, because a
  −0.4% residual change on 2 of 72 blocks does not move P.
* The 4-bit arm counts its scale array (one fp16 per 32 entries); a real packed format needs exactly that.

## What would change the verdict

* A decoder family whose residual at **fixed rank 256 on the V blocks** drops ≥10%. V sits at 0.16–0.32 there and
  dominates the aggregate; nothing measured comes within 3%.
* Evidence that the codec can afford a latent rank **below 64** — the only regime where the nonlinear gain is real
  (1.26×) — but at rank 64 the residual is 0.30, which no ratio target survives.
* A cap that makes assets binding (e.g. 1 MiB): then sharing and 4-bit go live, and both are **linear**.

## Files

| file | what |
|---|---|
| `calib.py`, `calib2.py` | anchor calibration: which coordinate reproduces 0.0419 (none exactly; 0.0462 is the closest, energy definition) |
| `n4b.py` | linear rank sweep (int8 + naive 4-bit), per-coordinate φ, random features with an `id` control, sharing across 36 layers. 340 s |
| `n4b_fair.py` | the three arms that must not be strawmen: MLP with a live gradient, 4-bit with group-32 scales, φ with standardised features + val ridge. 430 s |
| `n4b_pure.py` | the equal-assets arm: pure factorised nonlinear decoder at exactly the anchor's parameter count, closed form. 36 s |
| `summarise.py`, `make_report.py` | the equal-assets / rank-equivalent arithmetic, and the JSON emitter |
| `n4b_*.json` | raw numbers |
