# COV2 — how many cells should a body position keep, and should part of the budget stay global?

ds-COV2, 2026-12-13. CPU only, **0 GPU, 0 SU**. Worktree `ds-latent` on this
machine (branch `research/ds-latent`). Deliverable `reports/cov2.json`, raw `out/cov2/`.

## Verdict

**k = 9 is budget-correct but keep .03 is the wrong keep to test coverage at, and B is not a coverage variant.**

1. **At keep .03 on a 4k context the global baseline starves 3964 of 4092 body positions.** The forced tail
   costs `288 × 128 = 36864` slots and the whole keep-.03 budget is `round(.03 × 288 × 4092) = 35355`, so
   `max(35355, 36864) = 36864` buys exactly the 128 tail tokens and nothing else. A win by A over that arm is a
   tail/body effect, not a coverage effect. Global stops starving positions at **keep .08** (0 starved); .05
   starves 256, .12 starves 0. **Run A/B at .08 (k=23) or .12 (k=35)**; if .03 is the only affordable cell, set
   `KVH_TAIL=0` on both arms.
2. **B (`coverage_floor`) is global with a 1-cell floor.** It keeps 96.0 / 100.0 / 99.9 / 98.7 / 99.6 % of the
   same slots the no-tail global selection keeps at keep .03/.05/.08/.12/.18. Its shape is global's: min 1,
   median 8–52, max 33–118 against global's min 0–1, median 8–52, max 33–118. It repairs the starved positions
   for ~0.4 % of the budget but does not move the allocation. As a GPU arm it duplicates global.
3. **C (`coverage_tier`) is A with a small stretch at the top.** It reproduces A's median at every keep and only
   moves the max (27 vs A's flat 9 at keep .03; 116 vs 35 at .12), leaving 1–7 positions at the floor. It does
   sit between A and global (overlap .72–.92), but the tier has little to work with: the per-position score
   total spans only **2.0×** after removing its offset (min −251, median −186, max −121), and the two weight
   choices rank positions almost independently (Spearman(max, zsum) = **0.15**).

So: **A and C are the two arms worth a GPU hour; drop B.** At keep .08 the pair is `A 23/23/23` against
`C 1/22/76` at the same 94116 slots — the question "should important positions take more" with the ratio held
fixed. C wins only if depth at the top is worth more than the ~22 extra cells A hands to the ~1600 positions C
leaves at the floor. That is a P question, not an arithmetic one.

## The slot table

`cells per body position` (min / median / max), slots spent, and overlap with the no-tail global top set.
nbody = 4092, cells = 288, budget = k·nbody for A/B/C so a difference is allocation, never ratio.

| keep | k | variant | min | med | max | slots | starved | at 1 | > k | top 1 % of positions | overlap w/ global |
|---|---|---|---|---|---|---|---|---|---|---|---|
| .03 | 9 | global, tail 128 | 0 | 0 | 288 | 36864 | **3964** | 0 | 128 | .312 | — |
| .03 | 9 | global, no tail | 0 | 8 | 33 | 35355 | 108 | 155 | 1674 | .028 | 1.000 |
| .03 | 9 | **A** coverage | 9 | 9 | 9 | 36828 | 0 | 0 | 0 | .010 | — |
| .03 | 9 | **B** floor | 1 | 8 | 35 | 36828 | 0 | 247 | 1770 | .028 | **.960** |
| .03 | 9 | **C** tier zmax | 1 | 8 | 29 | 36828 | 0 | 2 | 1529 | .025 | .717 |
| .08 | 23 | global, tail 128 | 0 | 15 | 288 | 94280 | 26 | 59 | 601 | .122 | — |
| .08 | 23 | global, no tail | 1 | 23 | 71 | 94280 | 0 | 4 | 1955 | .023 | 1.000 |
| .08 | 23 | **A** coverage | 23 | 23 | 23 | 94116 | 0 | 0 | 0 | .010 | — |
| .08 | 23 | **B** floor | 1 | 23 | 71 | 94116 | 0 | 4 | 1953 | .023 | **.999** |
| .08 | 23 | **C** tier zmax | 1 | 22 | 76 | 94116 | 0 | 1 | 1666 | .025 | .766 |
| .12 | 35 | global, no tail | 1 | 34 | 86 | 141420 | 0 | 1 | 1852 | .022 | 1.000 |
| .12 | 35 | **A** coverage | 35 | 35 | 35 | 143220 | 0 | 0 | 0 | .010 | — |
| .12 | 35 | **B** floor | 1 | 35 | 88 | 143220 | 0 | 1 | 1929 | .022 | **.987** |
| .12 | 35 | **C** tier zmax | 1 | 33 | 116 | 143220 | 0 | 1 | 1698 | .025 | .771 |

All five keeps and all four `KVH_COVW` weights are in `reports/cov2.json` (`slot_table`). "starved" = positions
with zero cells; "at 1" = positions with exactly the floor; "top 1 %" = share of slots held by the 41 best-served
positions.

## The tail is the confound, and it is arithmetic, not luck

`_select` keeps `max(round(keep·288·nbody), 288·ntail)` slots and sets the tail columns to `+inf`. So global
starves body positions whenever `keep ≤ TAIL/nbody` — `128/4092 = .0313` on a 4k context, `128/16380 = .0078` on
16k. The keep-.03 RULER runs were at 16k, where the tail is 26 % of the budget and global is *not* degenerate;
on a 4k proxy at keep .03 it *is*. Reproducing keep .03 on generic4k therefore measures something the 16k runs
did not.

A second consequence, from reading the shipped code: `coverage` keeps the `+inf` convention, so the tail
positions are *thinned from 288 cells to k* and the k they keep are chosen arbitrarily among the 288 tied
`+inf` values. `coverage` with `KVH_TAIL=128` and with `KVH_TAIL=0` give identical counts (9/9/9); the flag
changes **which** cells the tail keeps, not how many. That is a behaviour change nobody asked for and it is
large — the tail is 45 % of the bytes at keep .03 (r20).

## What was run, exactly

- `out/cov2/dell/scores.npy` — S[36, 8, 4096], the KVzap score matrix of `captured/generic4k.pt`.
  Token ids recovered from the capture's layer-0 K by matching all 4096 rows against the 151936-token
  vocabulary (median relative error **2.2e-3** against a bf16 floor of 3.9e-3, `out/cov2/recover.json`), so the
  score matrix is the one the deployed selector would compute on that exact prefill.
- The prefill ran on **dell** (CPU, 16 threads, `avx512_bf16`, 47 s, `model.model` so no lm_head), per the
  3060-only-light-work rule. Head `nvidia/KVzap-linear-Qwen3-8B@bfb0a917`, bf16 matmul widened after, as
  `v16.observe_prefill` does. 0 GPU, 0 SU.
- Every number in the table comes from calling the **shipped** `v16.KVCompressor._select`, not a copy:
  `notes/cov2/analyze.py` imports `kvhack/solutions/v16.py` and asserts, for every A/B/C row,
  `slots == k·nbody` and `starved == 0`.
- Regression guard: the `global` and `coverage` paths are **bit-identical** to `search/ds-lead`'s v16.py at
  keep .03/.05/.12/.18 × tail 128/0 (16/16 identical masks).

## The code

`kvhack/solutions/v16.py` (copied from `search/ds-lead`, so `git diff search/ds-lead -- kvhack/solutions/v16.py`
is the whole change):

| `KVH_SELMODE` | rule |
|---|---|
| `global` | unchanged |
| `coverage` | unchanged: k cells per body position |
| `coverage_floor` | 1 cell per position (its own best), then the remaining `k·nbody − nbody` slots go to the globally best cells the floor did not take |
| `coverage_tier` | 1 cell per position, then `counts_p = min(288, 1 + floor(α·w_p))` with α bisected so the sum is exactly `k·nbody`; `KVH_COVW ∈ {sum, max, zsum, zmax}` picks `w_p` from the position's 288 cell scores |

Both new modes spend exactly what `coverage` spends, so a P difference between them is allocation and not ratio.
They do not apply the `+inf` tail: a `+inf` column would take the whole free budget and the per-position rule
would stop meaning anything.

## Not done, and why

- **No P number.** This is allocation arithmetic on one 4k prefill. Whether 22 cells on the top positions are
  worth more than 22 cells on 1600 floor positions is exactly what the A/B run has to answer.
- **One item, one 4k WikiText segment.** The starvation counts at keep .03 follow from the budget, not from
  sampling. The B-vs-global overlap and the C spread are one-item measurements.
- **A rank-based tier** (give position p its quantile rank's worth of cells) would spread harder than the linear
  waterfill. Not run: the 2.0× span of the position total says the ordering itself is weak, and
  Spearman(max, zsum) = 0.15 says the ordering is not robust to the choice of weight.
