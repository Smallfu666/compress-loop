# r4c — last-k-token attention instead of the all-query mean (issue #21, second form), prereg

**Preregistered before the measured run.** One GPU job (`dsrun r4c`), dev slice s16 = RULER 16384,
`--skip 4 --per-task 2` = 26 items, identity baseline = the cached uncompressed run on the same items
(`$KVH_STORE/base/b968826d/s16.jsonl`, 26 items, score_sum 22.9).

## Why this is not r3a again

r3a ranked with the mean causal softmax mass over **all** prefill queries and measured **P 19.21** against a
**92.14** KVzap control at keep .12 — the mechanism, not an implementation artifact (raw mass, log mass and a
per-head rank all landed on 19.21). r3a's own diagnosis: each head's softmax mass sums to `hq/hk = 4.0` by
construction, so a global top-k on mass hands every (layer, head) ~12 % of the budget (11.0–13.2 % measured) and
two thirds of the cells that KVzap starves are exactly the cells that had to be starved.

Two things change here, and they are the only two:

1. **Which queries.** Only the **last `KVH_LASTK=64`** queries of the prefill. The prefill sees the context only
   (the question is fed through the compressed cache afterwards), so the last context tokens are the queries that
   sit nearest where the question will be, and they are the closest thing compress() can see to decode-time
   behaviour. All-query mass instead averages over the whole context, most of which is far from the question.
2. **What is compared across heads.** `lastlogit` drops the softmax: it is the mean **pre-softmax logit** those
   last-64 queries put on the slot. That quantity is not normalised per query, so it is free to rank one
   (layer, head) above another — the cross-head scale a mass score cannot carry, and the thing r2a showed matters
   (forcing an equal per-head budget with a z-scored KVzap score collapsed P to 47.67).

## Arms (keep .12, identical codec, identical assets sha256 `3164217b…`, all packed from `solutions/v14.py`)

| arm | `KVH_SEL` | compress.py sha256 | role |
|---|---|---|---|
| `v14_kvzap64` | kvzap | `d94b124b…` | control: the shipped ranker at the same budget, same job |
| `v14_lastk64` | lastk | `f41b9364…` | **primary**: last-64-query attention mass |
| `v14_lastlogit64` | lastlogit | `867783ae…` | secondary: last-64-query mean pre-softmax logit (not a softmax) |

Common: `KVH_KEEP=0.12 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_NORM_K=row KVH_ATTNQ=1024 KVH_LASTK=64`,
`--unit head --fit all`, basis `klt_v1.pt` sha `a3fda41b…`, scorer `assets_kvzap.pt` sha `165f42f7…`.
The three arms run concurrently on the one GPU (r3b's method); item time is contended and is not a timing claim.

## Decision rules (fixed before the run)

* **Gate 0 (CPU, must pass before the axis is allowed to mean anything)**: if the last-64-query mass and the
  all-query mass rank the same rows — Spearman over the body pool **> 0.9** — then this axis is r3a's axis wearing
  a different query set and it is dead whatever P says. Measured by the `KVH_R4C_PROBE=1` dump inside the lastk arm
  (its own prefill, first item) and by `notes/r4c_cpu_check.py`.
* **Primary**: `lastk64` vs `kvzap64`, same 26 items, paired. **Drop the axis** if `P(lastk64) − P(kvzap64) < 2.0`.
  One item is 4.4 % of the base score sum (22.9), so 2.0 points is ~2 items: above item noise.
* **Secondary, reported not decisive**: `lastlogit64`. It is the arm that tests the "not an equaliser" claim; if it
  is the only survivor it gets its own round, it does not rescue the mass form.
* **Ceiling**: the codec at keep .12 measures ~102× (r3a: 101.96× control, 97.8× attention). The public gate is
  P ≥ 95 and the control is already at 92.14, so a usable candidate needs **+3** on the control. Arithmetic
  ceiling if the ranker works: **~102× @ P ≈ 95**, i.e. submittable; nothing here reaches 137×.

## What this cannot show

The proxy and the dump are public repo prose and one dev item; the slice is 26 RULER items. Per K2 only the dev
aggregate comes back: no validation, test or per-item answer outside the dev slice is read.

## Measured

_(filled in after the run)_
