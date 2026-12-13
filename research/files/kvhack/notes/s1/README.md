# S1: refill evicted rows from the token ids alone (CPU, Qwen3-0.6B)

**Idea.** Every past method stores KV values for the positions it keeps, and nothing for the others. But each KV row
is a deterministic function of the prompt. Layer 0's pre-RoPE K is a function of one token, and deeper layers mostly
of a short local window plus context.

So the archive stores the token ids (`compress` already receives `input_ids`) and the rows a selector keeps. The
decoder rebuilds every other row from a model-free surrogate in `assets.pt`:
- a per-layer ridge map from reduced embeddings of the token and its 3 predecessors to that position's pre-RoPE K
  and V for all KV heads;
- RoPE re-applied at the original position.

Every position is present again, unlike drop (A) or P11's one summary row (B). There is no dictionary, low rank on
KV, KLT, replay selection or rANS in the new part. #113 N1 maps a token to a prototype *across files*, plus a coded
residual for every row. Here no residual is coded for the refilled rows, and the map sees a token window.

## Full cost at 8B (per token, at 8k)

| part | bytes |
|---|---|
| token ids, 18 bits raw | 2.25 |
| kept rows, keep .10 at c30_side's measured 36.21 B per kept (token, KV head) | 0.10 × 288 × 36.21 = 1042.8 |
| total | ≈ 1045 → **141×** (120× allows 1228.8) |

**Assets** for 36 layers × 2048 outputs, fp16:
- rank 64: table 151936 × 64 (19.4 MB) plus maps 36 × 257 × 2048 (37.9 MB), so 57.3 MB;
- rank 128: 114.6 MB, over the 100 MiB cap even before v10's own assets.

So only about rank ≤ 96 is deployable on 8B.

## Cheapest test (this run)

- **Model and data:** local Qwen3-0.6B (P11's capture and documents).
  - The surrogate is fitted on documents 101–103.
  - It is scored on documents 104 and 105, 30 independent lookup lines each.
- **Selection:** keep .10 by window mass, as P11.
- **Metric:** SSE of attention output and logZ against the full cache, pooled over layers, query heads and lines, as P11.

**Arms:**
- full;
- A: drop;
- B: P11 mean summary;
- F64, F128 and F1024: fill from reduced embeddings, where F1024 is the full 0.6B embedding and an upper bound.

Also reported: the surrogate's R² for K and V per layer.

**Gate, fixed before the run:** fill must reach output SSE ≤ 0.8 × A **and** logZ SSE ≤ A.
- F64 passing → pass;
- only F128 passing → unclear;
- otherwise → fail.

Fitting on the same synthetic distribution as the test makes this optimistic. A fail kills the idea; a pass only
motivates an 8B check.

## Result (4750a39, local CPU, 2 threads, rc 0, 385 s including 128 s of fitting)

Held SSE against the full cache relative to drop (A), pooled over documents 104 and 105, 60 held lines:

| arm | output | logZ |
|---|---|---|
| A drop | 1.000 | 1.000 |
| B P11 mean summary | 0.896 | 0.872 |
| **F64** | **0.442** | **0.343** |
| F128 | 0.397 | 0.293 |
| F1024 (full embedding, counterfactual) | 0.394 | 0.279 |

- Both documents agree: F64 is 0.461/0.358 on 104 and 0.418/0.327 on 105.
- Surrogate R² (median over layers): F64 K .75, V .78; F128 K .78, V .81.
  - Layer 0 is .97 at rank 64 and .999 at rank 128.
  - Middle layers are only .42–.54.
- **Gate passes at F64.**

**What this does not show.**
- **In distribution:** the surrogate was fitted on documents from the same synthetic generator (names, cities, filler
  sentences) as the test documents.
- **Not submittable as built.** `decompress` may not use the model's weights or a copy of them.
  - F1024 is the embedding matrix itself: a counterfactual upper bound only, not submittable.
  - F64 and F128 are PCA projections of that matrix, so they are not submittable either.
- **Next check:** a token table and map learned only from public calibration text, with K/V activations as targets,
  scored on documents of a different kind. The asset budget and the rules are checked again then.
- **Not shown:** containment or P on Qwen3-8B; no GPU and no submission here.
