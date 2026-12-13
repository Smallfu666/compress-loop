# N7g — do groups {2,5,7} drop together, and what does the predictor cost?

ds-N7g, 2026-12-13. Branch `research/ds-latent`. Cap **12 SU**, time box 80 min. Deliverable `reports/n7g.json`.

The goal is no longer 150×: **top three on the board is 137.27×**, and dropping 3 of the 8 KV head groups
removes 37.5 % of the rows, which is 86.82 → **138.91×** at an unchanged per-element rate. N7f measured
groups 2, 5 and 7 recurring in pairs that lost nothing (`(3,2)`, `(3,7)`, `(2,5)` all 0.0 %), on n=7 and
never three at once. This round asks the one question that decides the top-three route: **what does
dropping {2,5,7} together cost, and what is the net ratio after the predictor is paid for?**

## Pre-registered before the run

- **Metric: `substring`** (the harness's designated score; `bench2.score_row`). Not `token_f1`: N7e showed it
  tracks output length on substring-selected items.
- **Item pool: the RULER s16 items at identity score 1.0 — 23 items**, not LongBench. N7f's ceiling-first LB
  pool collapsed to 7 items (14.29 % quantum, no resolution below one item); RULER has 23 (4.35 % quantum).
  Selection is `harness.load_items([16384], per_task=2, seed="kvh", skip=2)` (26 items) filtered to
  `score >= 1.0` in `tools/e1_baselines/ruler_r16_skip2.jsonl`; the run re-checks that identity scores 1.0
  on every selected item in its own `identity` cell.
- **`passage_retrieval_en` excluded** (a full paragraph generated per cell, 188 s; N7e timed out on it).
  No RULER s16 item with identity 1.0 is a passage_retrieval item, so this changes nothing here.
- **Gate allows identity to TIE for best** — `substring` is binary and ties are normal.
- **Budget sized from the slowest task, not the mean**: the run stops in lockstep at `--budget-s`, so every
  cell keeps the same item count. Decode dominates (~1.5 s/cell/item at 16k); a RULER niah cell generates
  ~20 tokens, `vt`/`fwe` slightly more.

## Arms — 8 registered cells + 2 exploratory

| arm | cells | question |
|---|---|---|
| A | `A_257` = drop **{2,5,7}** | is the top-three route's loss ≤ 5 %? |
| B | `B_157`, `B_247`, `B_256` — one neighbour of each of 2, 5, 7 | is it these three, or is any triple this cheap? |
| C | `C_246`, `C_057` — two random triples, `random.Random("n7g-control").sample` over the 56, fixed here | control for "any three groups" |
| — | `identity`, `all8_bits2` | gate: identity at the top with ties, all8 worst |

Exploratory, not part of the decision line, because the cost question needs them:

| cell | question |
|---|---|
| `A_257_r64` | drop {2,5,7} with every predictor matrix truncated to rank 64 (9.44 MB instead of 35.39 MB) — is the cheap matrix enough? |
| `A_257_xitem` | drop {2,5,7} with the predictor **fitted on the previous item** (item *i* uses item *i−1*'s W) — how much does the oracle's per-item fit buy? This is the direction a global assets matrix moves in. |

`A_257_xitem` is pessimistic in a specific way: one donor item, not a fit over many. It bounds the
oracle-vs-global gap from below, not exactly.

## Decision line (fixed, not edited after)

Let `dP(cell) = 100 · (1 − Σ substring_cell / Σ substring_identity)` on the same items, and let
`lost(cell)` be the number of items whose `substring` fell from 1.0 to 0.

- **PROMISING** — `dP(A_257) <= 5.0` **and** A beats the best of the five other triples by **>= 2 items**
  (8.70 points). That margin is the resolution at n=23; a smaller one is one item and means nothing.
- **UNCLEAR** — `dP(A_257)` in (5.0, 15.0].
- **DEAD** — `dP(A_257) > 15.0`, or `dP(A_257) <= 5.0` but some other triple is within two items of it
  (then {2,5,7} is not special and the B/C arm has done its job).
- Gate failure (identity not at the top with ties allowed, or `all8_bits2` not worst) → **INVALID**.

A PROMISING verdict on loss is **not** a PROMISING verdict on the ratio: see the cost model below, which is
decided by arithmetic, not by this run.

## The cost model, written before the run

The task asks for the **net** ratio, not the number of groups dropped. One group is 1/8 of the head
dimension, so the archive keeps `(1 − k/8)` of its rows, and the codec's rate per element is unchanged:
`nbytes_kept = (1 − k/8) · orig / R_base`, with `R_base = 86.82` and `orig = n · 8 · 128 · 2 · 36 · 2`
bytes (K and V, bf16, 36 layers, 8 KV heads, head_dim 128 — this reproduces the harness's `orig` exactly).

The predictor for `k` dropped groups from `m = 8 − k` sources is one `(m·128) × (k·128)` matrix per layer
per kind, so **`W_bf16 = m · k · 128 · 128 · 2 · 36 · 2` bytes**, and

```
R_net(charged per item) = Σorig / ( (1 − k/8)·Σorig/R_base + n_items · W )
R_net(W in assets)      = R_base / (1 − k/8)
```

On the 23 selected items (Σorig = 55.83 GB):

| k | m | W bf16 | R if W is charged per item | R if W is global (assets) |
|---|---|---|---|---|
| 1 | 7 | 16.52 MB | 59.2× | 99.22× |
| 2 | 6 | 28.31 MB | 49.3× | 115.76× |
| **3** | **5** | **35.39 MB** | **45.9×** | **138.91×** |
| 4 | 4 | 37.75 MB | 46.9× | 173.64× |

Two consequences, both arithmetic and both fixed before any cell is run:

1. **A per-item predictor destroys the ladder.** Dropping one group already takes 86.82× down to 59.2×,
   and three groups to 45.9× — worse than not dropping anything. The 138.91× figure is only reachable if
   the matrix is stored once and shared, i.e. in `assets.pt`, where the score formula does not count it.
2. **Cheaper matrices change the answer.** int8 halves W (k=3 → 69.0×); a rank-64 factorisation is 9.44 MB
   (→ 90.2×); rank 16 is 2.36 MB (→ 122.4×); rank 8 would be 1.18 MB (→ 130.6×). Only the assets route
   reaches 138.91×, and it needs `W` under whatever cap the contest puts on `assets.pt` — the repo's own
   guard is 100 MiB and v10 already spends ~91 MiB of it.

So this run answers **the loss**; the cost table above answers **the net ratio**; and `A_257_r64` /
`A_257_xitem` say how much of the loss survives a matrix that is cheap enough to be plausible.

## Bounds carried from N7f, and one more

1. **The predictor is a per-item oracle ridge** fitted on the very KV it reconstructs. Every loss below is a
   **lower bound** on a real codec's. `A_257_xitem` measures that gap for one donor item.
2. **The `substring` quantum is 4.35 %** at n=23, so "≤ 5 %" means "at most one item lost".
3. **New here: the ratio arithmetic assumes the codec's per-element rate is unchanged** when 3 of 8 groups
   are removed. For a per-element codec (KLT + step + rANS, v10) that is right; for a keep-fraction codec
   whose budget is global it is also right at fixed `KVH_KEEP`. It would be *pessimistic* if the saved
   budget were re-spent on the kept groups, which this run does not do.

## Result — INVALID by the registered gate; the substance is DEAD

`reports/n7g.json`. Job 1024323, COMPLETED, 615 s elapsed, **10.25 SU** (+0.5 SU lost to two selftest bugs
that failed before any model load). 23 items × 10 cells, harness cross-check **5/5**.

| cell | substring loss | items lost | harness-score loss |
|---|---|---|---|
| identity | 0.0 % | 0 | 0.0 % |
| **A {2,5,7}** | **13.04 %** | **3** | 13.91 % |
| B {1,5,7} | 17.39 % | 4 | 20.22 % |
| B {2,4,7} | **8.70 %** | **2** | 8.70 % |
| B {2,5,6} | 34.78 % | 8 | 45.22 % |
| C {2,4,6} | 17.39 % | 4 | 18.48 % |
| C {0,5,7} | 13.04 % | 3 | 13.91 % |
| all8_bits2 | 86.96 % | 20 | 92.75 % |
| A, rank-64 matrices | 91.30 % | 21 | 94.78 % |
| A, predictor from the previous item | 17.39 % | 4 | 17.39 % |

The registered gate fails on one clause: `all8_bits2` is **not** the worst cell, because the exploratory
rank-64 cell (91.30 %) is worse than it. So the decision line cannot be applied and the verdict is
**INVALID**, not DEAD. Restricted to the eight registered cells the same gate passes (identity best with
ties, all8 worst at 86.96 % against the worst registered arm's 34.78 %).

### What the cells say anyway, and it is not ambiguous

- **A loses 13.04 %** — 3 of 23 items — inside the 5–15 % `UNCLEAR` band of the decision table. The loss is
  real and is a *lower* bound (oracle per-item fit).
- **{2,5,7} is not the best triple.** `{2,4,7}` loses 8.70 %, one item less, and its lost set
  `{qa_1-2, qa_2-3}` is a **subset** of A's `{niah_multikey_1-3, qa_1-2, qa_2-3}`. The whole difference
  between the two triples is one item. `qa_1-2` is lost by every three-group recon cell, so it carries no
  information about which groups to drop.
- **The cheap matrix does not exist.** Rank-64 (9.44 MB) loses 91.30 % — worse than 2-bit on all eight
  groups. The predictor needs near-full rank, so the factorised route to a per-item-affordable matrix is
  closed at this rank.
- **The oracle buys little.** Fitting on the previous item instead of the item itself costs 18.18 % on the
  22 applicable items against 13.04 %: about 5 points, 1.2 items. A global fit would therefore not rescue
  A into the ≤ 5 % band.

### The net ratio, which is the answer to the question that was asked

The 138.91× ladder entry assumes the predictor is free. It is not:

| k dropped | predictor (bf16) | net ratio if charged per item | net ratio if global (assets) |
|---|---|---|---|
| 1 | 16.52 MB | 58.0× | 99.22× |
| 2 | 28.31 MB | 47.8× | 115.76× |
| **3** | **35.39 MB** | **45.9×** | **138.91×** |
| 4 | 37.75 MB | 46.9× | 173.64× |

Σorig on these 23 items is 55.83 GB, so at 86.82× the kept 5/8 is a 401.9 MB archive and the predictor is
35.39 MB *per item* — 8.8 % of the archive for 37.5 % fewer rows, and the ratio **falls below the 86.82× we
already have**. Only a matrix stored once, in `assets.pt`, reaches 138.91×, and the repo's own guard is
100 MiB with v10 already spending ~91 MiB.

So: **top three was never reachable from this mechanism.** Even the assets route needs a ≤ 5 % loss to be
worth 138.91×, and the best measured triple at 8.70 % is not {2,5,7}; the per-item route is a ratio *loss*
whatever the loss is; and the cheap-matrix route loses 91 % of the items.

### Bounds

1. Oracle per-item ridge: every loss here is a lower bound. Measured gap to a non-oracle fit: ~5 points.
2. Quantum 4.35 % at n=23: "≤ 5 %" means at most one item, and one item separates A from B_247.
3. The ratio arithmetic assumes an unchanged per-element rate; re-spending the saved budget on the kept
   groups would make it pessimistic, and this run does not do that.
