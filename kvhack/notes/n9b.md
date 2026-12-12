# N9b — eviction and quantisation, separated by a same-mask teacher

ds-N9b, 2026-12-13. Worktree `ds-latent`, branch `research/ds-latent`. nano4, 1 GPU, cap 6 SU.

## Why the first N9 test does not count

`notes/n9/n9_falsify.py` judged the ±1 repair by next-token argmax agreement of a 12 %-keep, step-2.1
cache against a full cache. Both damages were present at once, so nothing in that number says whether
the repair failed or whether the eviction had already destroyed the signal it was trying to protect.
It has since been run by ds-N9 (`reports/n9_falsify.json`, also DEAD at keep 0.12 / step 2.1); that
result and this one agree, but only this run can say *why*, which is the point of the five arms.

## Design: five arms, one mask

`kvhack/tools/n9b.py`. The first `n - 1024` tokens of a 16 k RULER context are compressed; the last
1024 are teacher-forced through the cache, so every arm sees the same history and only the past
differs. No generation, no MSE, no P.

| arm | retention | coding | what it isolates |
|---|---|---|---|
| A | 100 % | BF16, the full cache | reference teacher |
| B | 20 % | none: the kept rows exactly | eviction alone |
| C | 20 % | nearest bin, deployed steps K 0.5 / V 0.7 | eviction + quantisation |
| D | 20 % | N9 ±1, same mask and steps as C | the repair |
| E | 20 % | N9 ±1 at step × 2 | quality at ~1 bit/symbol less |

B, C, D and E share one `_select` mask. B keeps the sink rows raw as well, so B carries no coding at
all; the 4-bit sink quantiser enters only from C on, and is part of the quantisation cost by
construction. Metric: mean KL(A‖X) over the 1023 next-token positions, and argmax agreement with A.

```
eviction_cost = KL(A‖B)
quant_cost    = KL(A‖C) - KL(A‖B)
n9_recovery   = (KL(A‖C) - KL(A‖D)) / (KL(A‖C) - KL(A‖B))
```

The repair minimises output-direction error, not reconstruction error: for one kept row the error in
the codec's normalised KLT coordinates is `e`, the downstream change is `W B e`, so the energy is
`e^T M e` with `M = B^T W^T W B`. K takes `W` = the q_proj rows of the two query heads the kv head
serves (q_norm pins ‖q‖, so ‖W δk‖ is the logit change; RoPE is a rotation at a shared position and
drops out). V takes `W` = the o_proj columns of those two heads, one Gram per head, summed. Attention
weights scale each row's energy by `a_t ≥ 0`, which cannot flip a per-row sign decision, so the
weight-only `M` is exact. Two sweeps of coordinate descent, ±1 only, on coded columns only.

Note that for a *diagonal* `M` this scheme can never fire: nearest-bin is already optimal for a pure
reconstruction target. Any gain therefore has to come from `M`'s off-diagonal structure in the KLT
basis, i.e. from the input-optimal basis not being output-optimal. The job logs
`off-diagonal/diagonal energy` of `M` so the result can be read against that.

## Decision, written before the run

- `n9_recovery ≥ 50 %` → N9 works, arm E decides the contest value.
- `n9_recovery < 20 %` → N9 is dead; a ±1 move cannot pay for itself.
- 20–50 % → edge, report and do not build on it.

Arm E is the contest question: if E's KL is close to C's while its symbol count is ~1 bit/symbol
lower, the 150× route is open. If E is much worse than C, N9 buys nothing at coarser steps and the
route is closed.

Judged on `n9_recovery` from KL. Argmax agreement is reported as a second view, not as the verdict —
that was the mistake the first time.

## Verdict: N9 is DEAD

Job 1023387, 46 s, 1 H200, 2.95 SU of the 6 SU cap. 4092 teacher-forced next-token positions per arm.

| arm | retention | coding | KL(A‖X) | argmax agree | coded symbols |
|---|---|---|---|---|---|
| A | 100 % | BF16 | 0 | 1.0000 | — |
| B | 20 % | none | 0.00574 | 0.9536 | 243.8 M |
| C | 20 % | nearest bin | 0.00617 | 0.9501 | 243.8 M |
| D | 20 % | N9 ±1 | 0.00715 | 0.9416 | 243.8 M |
| E | 20 % | N9 ±1, step ×2 | 0.01018 | 0.9396 | 226.1 M |

```
eviction_cost = 0.00574          (KL)
quant_cost    = 0.00043          = 7.5 % of the eviction cost
n9_recovery   = -2.27              -> DEAD (the line was < 20 %)
```

The repair is **negative**, not small. D sits 1.16× further from the teacher than C, and it is worse on 3 of
the 4 items (16384-niah_single_1-2 has every arm at KL 0 — the cache reproduces the teacher exactly there):

| item | B | C | D | E |
|---|---|---|---|---|
| 16384-niah_single_1-2 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| 16384-niah_multikey_2-2 | 0.00800 | 0.00827 | 0.01036 | 0.01528 |
| 16384-vt-2 | 0.00300 | 0.00210 | 0.00264 | 0.00158 |
| 16384-cwe-2 | 0.01197 | 0.01432 | 0.01560 | 0.02386 |

It fires on 14.2 % of coded symbols, so this is not an inert knob — the ±1 move is
actively harmful. `M` was not the obstacle: its off-diagonal energy is 0.48 of the diagonal,
so there was plenty of structure to exploit.

Mechanism (interpretation, not proof): the objective is `e^T M e` with `M` built from the weights alone,
i.e. averaged over every hidden direction a unit perturbation could take. The KL is set by the few
directions the actual queries use. A ±1 move lowers the weighted energy while raising the plain squared
error — `|e|` can go from `s/2` to `3s/2` — so the trade only pays when the weights' `M` matches the
context's queries. It does not.

## Arm E: the 150× route does not run through rounding

E is 1.65× C's KL with 93 % of C's coded symbols and ~1 bit/symbol less. At double the
step the repair still cannot hold C's quality, so N9 buys nothing at coarser steps either.

The decisive number is the split, not the repair: **quantisation is 7.5 % of the damage and eviction is
92.5 %.** A perfect repair could have moved KL by at most 0.0004 out of
0.0062. Effort spent on coding precision cannot pay while 20 % retention costs 13× more than
all the rounding put together — this is the same reading as N3 and E2-kill, now measured on the decode
side rather than on reconstruction.

## Limits, stated up front
- 4 items, one per task (`niah_single_1`, `niah_multikey_2`, `vt`, `cwe`), skip 2. 4092 next-token
  positions per arm in total. Small — the per-item table is above so a single-item sign flip is visible.
- The basis is `klt_v1.pt`'s float one, not the int8 one the judge rebuilds; that difference (~1e-3)
  is far below the step (0.5 / 0.7) and is common to all arms.
- The repair costs 0.40 s per item at 16 k, so it is affordable; it is simply worth nothing.
- `compress()` has no time limit, the gate's 16 k budget is 15 s and the deployed codec is at 24.5 s.

## What this does not say

- It does not say eviction cannot be improved — it says the *coding* half is not where the damage is.
  The next try belongs on the 92 % side: which rows `_select` drops, not how
  precisely the kept ones are stored.
- P was not measured, as instructed.
