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

One job, `dsrun r4c`, job **1019167** (COMPLETED, sacct elapsed 12:24), H200, torch 2.13.0+cu130,
transformers 5.19.0. Three arms concurrent, 26/26 items each, coverage COMPLETE, every arm kept 0.1202.

| arm | ranker | P | ratio | kept | Δ vs control |
|---|---|---|---|---|---|
| `v14_kvzap64` | shipped KVzap score | **90.39** | **101.96×** | 0.1202 | 0.00 |
| `v14_lastk64` | last-64-query attention mass | **19.94** | 94.16× | 0.1202 | **−70.45** |
| `v14_lastlogit64` | last-64-query mean pre-softmax logit | **37.55** | 102.31× | 0.1202 | **−52.84** |

Identity baseline score sum 22.90 on the same 26 items; P is identity-relative, paired inside the job.

### Gate 0 passed: the last-k signal is not the all-query signal

`R4C_PROBE` (the lastk arm's first item, n = 15 651, 4 505 184 body slots, its own prefill):

| pair | Spearman, global | Spearman, per-(layer, head) median | top-12 % Jaccard |
|---|---|---|---|
| last-64 mass vs all-query mass | **0.295** | 0.194 | 0.171 |
| last-64 mass vs KVzap | 0.413 | 0.421 | 0.164 |
| all-query mass vs KVzap | 0.349 | 0.296 | 0.134 |
| last-64 logit vs KVzap | 0.338 | 0.369 | **0.306** |

The preregistered kill was `> 0.9`; measured 0.295. So the axis was given a fair test — it is a genuinely different
query set and it selects genuinely different rows — and it still collapsed.

### Drop-if fired

Threshold: `lastk64 − kvzap64 ≥ +2.0`. Measured **−70.45** (35× the threshold, the same order as r3a's −72.93 for
all-query mass). The axis is dead in this form.

The one thing that survived, as a mechanism result: **the non-equalising form is worth +17.6 P over the equalising
one.** `lastlogit` (no softmax, so heads can outrank each other) reaches 37.55 against lastk's 19.94 and r3a's
all-query 19.21, and it has the highest row overlap with KVzap of any attention variant (Jaccard 0.306 vs 0.13–0.17).
That is direct evidence for r3a's equaliser diagnosis: removing the normalisation helps, by ~4 items' worth of score.
It is also 52.8 points short, so normalisation was never the whole story.

### Where the damage is: retrieval, not prose

By-task, lastlogit: `niah_single_1` 100 %, `niah_multikey_2` 50 %, `vt` 100 %, `fwe` 100 %, `qa_1` 100 %, but
`niah_single_2`, `niah_single_3`, `niah_multikey_1/3`, `niah_multivalue`, `niah_multiquery` all **0 %**. lastk is the
same shape, weaker (`niah_single_1` 50 %, everything else 0 %). Attention-based selection of any form preserves what
the *context currently looks at* and destroys what a *future question will look for*: the needle is attended to by
the question's retrieval heads, which compress() cannot see, and the last 64 context tokens attend locally and to
sinks. Any selector in this family (all-query mass, last-k mass, pre-softmax logit) is therefore anti-correlated with
the one thing NIAH measures.

### Run-to-run note

The control measured 90.39 here against r3a's 92.14 for the same `compress.py` (sha `d7e23bb0…`) on the same 26
items — 1.75 points, a different node and interpreter (torch 2.13.0+cu130 / transformers 5.19.0 here). The deltas
above are paired inside this job, so they are unaffected; the absolute P is only comparable within a job.
