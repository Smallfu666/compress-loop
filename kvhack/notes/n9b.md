# N9b — eviction and quantisation, separated by a same-mask teacher

ds-N9b, 2026-12-13. Worktree `ds-latent`, branch `research/ds-latent`. nano4, 1 GPU, cap 6 SU.

## Why the first N9 test does not count

`notes/n9/n9_falsify.py` judged the ±1 repair by next-token argmax agreement of a 12 %-keep, step-2.1
cache against a full cache. Both damages were present at once, so nothing in that number says whether
the repair failed or whether the eviction had already destroyed the signal it was trying to protect.
It also never produced a result file, so no number from it was ever used.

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

## Limits, stated up front

- 4 items, one per task (`niah_single_1`, `niah_multikey_2`, `vt`, `cwe`), skip 2. 4092 next-token
  positions per arm in total. Small: a per-item sign flip is visible and will be shown per item.
- The basis is `klt_v1.pt`'s float one, not the int8 one the judge rebuilds; that difference (~1e-3)
  is far below the step (0.5 / 0.7) and is common to all arms.
- Repair cost is reported as `t_repair` per item; `compress()` has no time limit, the gate's 16 k
  budget is 15 s and the deployed codec is at 24.5 s.
