# ds-LOWRANK: a fixed shared low-rank base at 300x, no eviction

**Verdict: DEAD at 300x, and dead as a family, not just as a design.** 0 GPU, 0 SU, 19 minutes of CPU.
Full numbers: `reports/lowrank.json`. Prereg, written before the first measurement: `$HOME/tmp/ds-lr/PREREG.md`.

**Question.** ilsao's public 174.75x / P 95.50 never evicts: one shared low-rank sketch per position over all
36 layers, and a single global byte budget deciding which units get residuals. At 300x we have 491 B/token
(3928 bits), which buys rank 910 at 4 bits per latent. Does that, plus a residual budget, clear P 80?

**Answer.** No. At exactly 300x the codec leaves **0.2315** relative residual, and E1 already measured what that
costs: **P 32.37 at 0.2889** on RULER r16, in these same coordinates, with these same quantiser factors.

| rank / bits / residual tier | bytes/token | ratio | rel. residual |
|---|---|---|---|
| r910 / 4 bit / none (**300x**) | 491.6 | 300.0 | **0.2363** (0.2315 on E1's shipped basis) |
| r910 / 4 bit / rank-256 residual to top 10% | 504.4 | 292.4 | 0.2341 |
| r910 / 4 bit / rank-256 residual to top 35% | 536.4 | 274.9 | 0.2291 |
| r1820 / 2 bit / none | 492.0 | 299.7 | 0.2784 |
| r2048 / 4 bit / none | 1061.1 | 139.0 | 0.1828 |

**The residual budget is the part that was worth testing, and it is the part that fails.** The three ways to
spend 363 B/token on residuals all die on the same two measurements:

- **Not sparse over positions.** The top 10% of positions hold 0.160-0.184 of the residual at every rank
  (uniform = 0.10); the top 1% holds 0.020-0.024. E2-kill found 0.0135 at top 1% on `generic4k` at rank 1400;
  this is the same flatness on a different capture, and — the part E2-kill could not speak to — it is *worse*
  at low rank (top 1% is 0.0197 at rank 256, the regime the "give the worst positions their full residual"
  idea needs).
- **Not low-rank.** A shared rank-256 basis fitted on the train-half residual keeps **0.0557** of it. A
  rank-32 residual projection for every position buys ~0.7% of the residual.
- **Measured anyway, in case the theory is wrong:** the residual tier at 4 bits for the top 35% of positions
  costs +44.8 B/token and moves 0.2363 to 0.2291. That is the same per-byte rate as buying more base rank,
  which is the real finding: **every byte in this family is worth ~1e-4 of relative residual**, so no
  allocation of a 491 B budget reaches 0.06 from here.

**How much budget the target actually needs.** P >= 80 has only ever been seen by us at reconstruction 0.0566
(#40's per-item oracle basis, rank 1400: RULER 92.8 / LB 62.9 / MRCR 63.5 at 6x, board 82.7). Two measured
points of this codec family give 9.4e-5 residual per B/token, so 0.06 costs **~2400 B/token = 62x**, not 300x.
The 300x+ leaderboard entries are not a global low-rank base.

**What makes the numbers trustworthy.** The shipped E1 basis (`assets_e1a.pt`, public-text fit, never saw
`generic16k`) was unpacked with `solutions/e1.py`'s own `unpack_basis` and truncated; on the held-out half it
gives 0.1949 at rank 1400 exact and 0.2892 at rank 1400 2-bit, against E1's GPU measurements of **0.1948** and
**0.2889**. Same bytes, same path, same arithmetic — which is why a CPU residual is allowed to price P here.
The self-fitted basis is reported alongside and agrees (0.2363 vs 0.2315 at the 300x point).

**Split.** `captured/generic16k.pt` (public WikiText calibration capture, `not_held_out: true` in its manifest),
body positions only, 4 sinks excluded: first half (8188) fits, second half (8192) measures. This is a proxy for
residual arithmetic, not a quality claim; every number is a floor on residual and therefore a ceiling on P.

**Why phase 2 was not run.** The prereg fixed "> 0.12 residual at 300x -> DEAD, no GPU" before any number
existed, and every variant landed at 0.22-0.24. A GPU run would spend ~0.2 SU to confirm P ~30 against an anchor
E1 measured at 32.37. The recipe, if someone wants the number anyway, is in `reports/lowrank.json`.

**Not killed by this.** (a) eviction plus a coverage mechanism — sgoina's official 15.14x / P 99.87 and
sunporay's 103.94x / P 92.36 both evict; (b) schemes that change coordinates *per position* or per head, which
are not bounded by the rho curve measured here, because a single global basis is the optimal rank-R subspace for
total error and any per-block allocation with the same total dimension count sits inside it; (c) the 60x-130x
region, where the same curve says this family is alive.

Artifacts: `$HOME/tmp/ds-lr/{lowrank2.json,e1basis_check.json,lowrank2.py,stage3.py,e1basis_check.py,PREREG.md}`.
