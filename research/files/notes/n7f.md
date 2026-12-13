# N7f — can h3 actually be dropped, and does dropping it compose?

ds-N7f, 2026-12-13. Branch `research/ds-latent`. 8 SU. Time box 70 min. Deliverable `reports/n7f.json`.

N7e found exactly one group, **h3**, where rebuilding it from the other 7 cost nothing on **both** metrics
(0.0 % on the instructed `substring`, −12.2 % on `token_f1) while its other degradations cost 9.8 %. h1, h5
and h6 also showed 0.0 % but were cheap under *every* degradation, i.e. unimportant rather than redundant.
This round asks whether h3's redundancy survives being combined, which is what an eviction codec needs.

## Pre-registered before the run

- **Metric: `substring`**, the harness's designated score. Not `token_f1`: N7e showed `token_f1` tracks
  output length on substring-selected items (identity spans 0.154–1.000 there) and a degradation can raise it.
- **Gate allows identity to TIE for best** — `substring` is binary and ties are the norm at this item count.
- **Items: `lb_passage_retrieval_en` excluded.** Those generate a full paragraph per cell and cost 188–193 s
  against 30–50 s for everything else; N7e timed out on exactly that.
- **Budget sized from the slowest surviving task**, not the mean.
- **Ceiling-first selection**: only items the untouched model already answers correctly. Conditional
  measurement — among items identity solves, what does dropping these groups cost.

## Three arms, 13 cells

| arm | cells | question |
|---|---|---|
| 1 | `recon_h3` | confirm N7e's 0.0 % |
| 2 | `recon_h3+h` for h ∈ {0,1,2,4,5,6,7} — **7 cells** | does h3's redundancy compose with another group? |
| 3 | two non-h3 groups dropped: **(0,1), (2,5), (4,7)** — 3 cells | is dropping two groups cheap *anyway*, h3 or not? |

Plus `identity` and `all8_bits2` (positive control). Arm 3 is the arm that decides whether arm 2 means
anything: if dropping any two groups is nearly free, h3 is not special.

## Decision line (fixed, not edited after)

- **PROMISING** — ≥ 3 of the 7 arm-2 pairs lose **≤ 5 %** `substring`, **and** arm 3's control loss is clearly
  larger (mean margin ≥ 5 points). Then h3's redundancy composes and the row can be dropped.
- **DEAD** — arm 2 and arm 3 within 5 points of each other: h3's specialness does not exist, dropping two
  groups is just cheap in general.
- otherwise **UNCLEAR**.
- Gate failure (identity not at the top with ties allowed, or `all8_bits2` not worst) → **INVALID**.

## The arithmetic that decides whether this is worth continuing

One KV head group is 1/8 of the head dimension, so dropping all of it removes ~12.5 % of the archive.
From the current ratio **86.82** and the **150×** bar:

| groups dropped | rows removed | ratio | vs 150× |
|---|---|---|---|
| 1 (h3 alone) | 12.5 % | **99.2** | short by 50.8× |
| 2 (h3 + one) | 25.0 % | **115.8** | short by 34.2× |
| 3 | 37.5 % | **138.9** | short by 11.1× |
| 4 | 50.0 % | **173.6** | **clears** |

**150× needs 42.1 % of the archive gone, i.e. 4 of the 8 head groups.** So a fully successful arm 2 —
h3 plus one other — reaches only **115.8×, still 34× short**. This try is therefore necessary but nowhere
near sufficient on its own: its value is whether the *pattern* extends to about four groups, not whether
h3 + 1 works.

## Cost caveats carried from N7e

The ridge predictor is fitted **per item on the very data it reconstructs** — an oracle. A global predictor
in `assets` would do worse, so every loss reported here is a **lower bound** on a real codec's. With two
groups dropped the predictors cost 1.5× the bytes of the two groups themselves per item, so this is a probe
of *existence*, not a costed codec.

## Result — DEAD

`reports/n7f.json`. Arms and decision line not edited. Job 1023710, COMPLETED, 130 s of run time,
**2.17 SU**. Gate passed, harness cross-check **7/7**.

| arm | mean substring loss | detail |
|---|---|---|
| 1 — h3 alone | **0.0 %** | confirms N7e |
| 2 — h3 + one (7 cells) | **10.21 %** | only **2 of 7** pairs at ≤ 5 % (`h3+2`, `h3+7`) |
| 3 — two non-h3 (3 cells) | **9.53 %** | `(2,5)` also free; `(0,1)` and `(4,7)` at 14.29 % |

Arm 2 and arm 3 differ by **0.68 points — 0.05 of one item.** Dropping two groups costs the same whether h3
is one of them or not. The second condition failed independently too: 2 of 7 pairs at ≤ 5 % against the
required 3. **h3's specialness does not survive composition.**

### What did appear

Three of the ten pairs lose nothing: **(3,2), (3,7), (2,5)**. Droppability is not random — groups **2, 5, 7**
recur — but it is not centred on h3, which is exactly what the control arm was built to catch. At n=7 this is
a hint about what to test next, not a finding.

### Is the try worth continuing? No, twice over

1. h3 is not special, so the premise is gone.
2. Even a **fully successful** arm 2 would remove 25 % of rows and take 86.82 → **115.76×, still 34.2× short**
   of 150×. Three groups reaches 138.91×; **four is the first that clears, at 173.64×**.

The question was never "is h3 free" but "can half the head dimension go", and this design answers neither.

### Why n=7, and it was not the budget

Ceiling-first on LongBench leaves 11 items at identity 1.0; excluding `lb_passage_retrieval_en` leaves **7**.
The job used 130 s of its 400 s budget — the pool was 7 before the run. At n=7 the `substring` quantum is
**14.29 %**, so any threshold below that means "zero items", and the arm-2 vs arm-3 margin cannot resolve
better than one item.

To resolve a 5 % loss the metric needs ≥ 20 items, or a continuous score monotone in correctness —
`token_f1` is not (N7e). The **23 RULER s16 items** at identity 1.0 are the larger pool, at roughly 2 s per
cell per item: 23 × 13 cells ≈ 10 minutes, so it needs a ~10 SU submit rather than 8.

One submit was lost to `apptainer: command not found` on the node (exit 127 at 0 s, no SU).
