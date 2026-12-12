# N7b — do KV head groups need *different* compressors? (re-review of N7)

ds-N7b, 2026-12-13. Worktree `ds-latent` under the compress-loop worktrees (branch `research/ds-latent`).
Cap 8 SU. Time box 75 min.

## Why N7 was returned

N7 measured per-head **variance** heterogeneity and read it as functional specialization. That is not the
claim. "This head's KV has a different variance profile" is a statement about a distribution; "this head
does retrieval and therefore needs a different representation" is a statement about **what the model loses
when the representation is degraded**. A distribution can be identical for two heads with different jobs,
and different for two heads with the same job.

## Hypothesis under test

Qwen3-8B is GQA: 8 KV heads, head_dim 128, 32 layers. The intervention unit is a **KV head group** =
KV head index `h` (0..7) across all 32 layers.

For each group `h` and each degradation `m`:

    Δ_{h,m} = P(identity) − P(intervention m applied to group h only)

**Primary (as instructed):** the 8×4 matrix, ratio `max_h Δ / min_h Δ` per column, verdict table
`>3×` PROMISING / `1.5–3×` UNCLEAR / `<1.5×` DEAD.

**Secondary, and this is the one that answers the actual question:** a pure magnitude spread across `h`
is *still the selection axis*. If every group ranks the four degradations identically and only the
magnitude differs, one scalar per group explains the whole matrix and a heterogeneous codec degenerates
into per-group bit allocation — which is N7 again. Specialization requires an **interaction**:

    I_{h,m} = Δ_{h,m} − mean_m(Δ_{h,·}) − mean_h(Δ_{·,m}) + mean(Δ)

`I ≠ 0` means the *best* compressor differs by group. I report both, and the secondary verdict gates the
recommendation. The primary verdict is reported verbatim as instructed so the two cannot be confused.

## The four degradations (all applied to prefill KV only; decode is untouched)

| id | what it does | models | cost of group h, bytes | ×group bf16 |
|---|---|---|---|---|
| `window25` | group h attends only to the most recent 25 % of positions | local head | 0.25 · n·128·2 + n/8 mask | 0.252 |
| `lowrank8` | rank-8 SVD of group h's K and V | context head | n·8·2 + 8·128·2 basis | 0.064 |
| `bits2` | per-token absmax symmetric 2-bit of K and V | compressible head | n·128·2/8 | 0.125 |
| `recon` | group h replaced by ridge least squares from the other 7 groups | redundant head | **2.75×** per item, ≈0 amortized | see note |

`recon` note: the 7×128×128 weights are fitted on the item's own tokens, so transmitting them costs
14.7 MB/layer-set against the group's own 8.4 MB at 16k — **the redundant-head codec is not a compression
unless the prediction matrix is global/amortized**. As a *probe* it is still the right test (does group h
carry information the other 7 do not). Reported as a probe, not offered as a codec.

Positive control: `all8_bits2` — every group at 2-bit. If that does not move the metric, the instrument is
insensitive and the null is uninformative (not evidence of no specialization).
Negative control: rank-128 is exactly identity, so Δ = 0 by construction; not run.

## Budget: the instructed design does not fit, by 23×

`./x gpu` prices worst case `GPUs × time_limit × 60 SU/h`. The H200 rate is 60 SU per GPU-hour
(`tools/*/su_ledger.py`), so **8 SU = 480 GPU-seconds**.

Measured from the committed identity baselines (0 SU, `kvhack/tools/e1_baselines/`):

| set | items | GPU-s per full pass |
|---|---|---|
| RULER s16 (`--lengths 16384 --skip 2 --per-task 2`) | 26 | 181.5 |
| LongBench dev (`--split dev`) | 39 | 153.3 |
| **one full pass** | **65** | **334.8 = 5.6 SU** |

- 33 passes (32 cells + control) × 65 items = **11 050 GPU-s = 184 SU = 23× the cap**.
- The cap buys **1.4 full passes**. One pass alone is 5.6 SU.

Two further facts from the same free baselines decide the item set:

- **RULER is at ceiling: 23 of 26 items already score 1.0**, identity score_sum 24.20. Total headroom is
  1.8 points, so ΔP over the whole 65-item set can move at most **5.1 P points** from RULER — the other
  45 points of possible movement is LongBench, where identity is 11.0/39.
- One item = **2.84 P points**. Any ΔP under ~3 P is below one item, i.e. below the resolution of the
  instructed metric.

### What is actually run

The prefill is **identical for all cells** — the intervention happens on the cache *after* prefill. So
prefill each item once and, per cell, clone the cache, degrade group `h`, and teacher-force the gold
answer through the degraded cache, reading its log-probability. One model load, one prefill per item,
34 cheap tail passes per item.

Endpoint, paired by item and by construction (the identity cell runs in the same process):

- `lp` = mean log-prob of the first ≤8 gold-answer tokens under the degraded cache. Continuous, so it has
  resolution far below one item.
- `Δ_{h,m} = mean_i (lp_identity,i − lp_{h,m},i)` — a paired difference.
- `retention` = fraction of identity-correct items whose greedy first token is still correct. This is the
  instructed metric (P) at item granularity, reported so the two can be compared.

This is a **sensitivity-limited probe**, and it is stated as such before the run:

- It answers the instructed question *for a large effect*. The PROMISING bar is a 3× spread (e.g. 20 pts
  vs 3 pts); an effect that size is visible on a paired continuous endpoint with a few dozen items.
- It **cannot** certify DEAD for a small effect. If every Δ is inside the noise floor, the honest verdict
  is `UNCLEAR (underpowered)` and the 184 SU run is the next purchase, not a different hypothesis.
- The driver stops launching cells at `--budget-s` and writes each cell as it completes, so a partial
  matrix is still readable.

## Decision line (written before the run)

Verdict per the instructed table on the group-mean Δ, with the pre-registered qualifications:

1. If `all8_bits2` moves the endpoint by less than 2× the identity-cell noise, the run is
   **INVALID (instrument insensitive)** — no verdict on the hypothesis.
2. Else if `max_h Δ / min_h Δ > 3` **and** `max_h Δ > 1 item` (2.84 P): **PROMISING**, and the secondary
   interaction decides whether it is specialization (`I ≠ 0`) or merely per-group importance.
3. `1.5–3×`: **UNCLEAR**.
4. `<1.5×`: **DEAD** — no functional differentiation at this granularity; a heterogeneous codec has no
   per-group signal to exploit.

Recorded as a claim only if the cell ordering is identical to this note and the identity cell reproduces
the committed baseline.

## Result — NO MEASUREMENT DELIVERED

`reports/n7b.json`. The decision line above was not edited.

The 8 SU was spent on the pipeline, not on the hypothesis. Five of seven submits died in the first
100 s on a defect, and the one that completed (254 s) returned a matrix that is invalid by
construction: `cell_path` omitted the group index, so all 8 groups appended to one file and the
id-keyed summary collapsed them to the last writer; the gold-answer log-probability was off by one
(step `j` predicts `ids[j+1]`, the code scored `ids[j]`), which inverted the sign so the all-groups
2-bit control appeared to *improve* the answer by 4.2 nats; and the identity row was computed once
and reused for every item. All three are fixed in `cf4538a`; the self-test and driver now refuse the
failure modes that produced them.

What the run did buy is a measured price list, which is the thing that was actually blocking this
question:

| items × 34 cells | GPU-s | SU |
|---|---|---|
| 5 (measured) | 171.8 | 2.9 |
| 12 | 472 | **7.9 — the whole cap** |
| 26 | 953 | 15.9 |
| 65 | 2293 | 38.2 |

Per item across all 34 cells: **34.4 GPU-s**. The instructed design — 33 full generation passes over
26 RULER + 39 LongBench items — is **184 SU**, 23× the cap, and one full pass alone is 5.6 SU.

Two facts from the free committed baselines bound the instrument regardless of budget: RULER s16
identity is **24.20/26 with 23 items already at 1.0**, so RULER's entire headroom is 5.1 P points of
the 65-item total, and one item is 2.84 P points. Any ΔP under ~3 P is below the resolution of the
instructed metric, so the PROMISING bar (a 3× spread, e.g. 20 pts vs 3 pts) is the only effect size
this design can see at any affordable item count.

Next purchase, in order: **8 SU once more** for the corrected 12-item matrix — read it as a screen,
where a flat result means "no large effect", not DEAD — then 16 SU for 26 items. The group ×
degradation interaction is what separates specialisation from the per-group importance N7 already
measured, and it should gate any heterogeneous-codec design.
