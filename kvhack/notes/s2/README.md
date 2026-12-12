# S2: adjacent deep layers share one direction per kept row (CPU, Qwen3-0.6B)

**Idea.** This trades cross-layer redundancy for more kept positions, a different principle from S1's synthesis
from tokens. Pair the adjacent layers of the deeper half: (14,15) … (26,27) on Qwen3-0.6B.
- In a pair, both layers keep the same positions, chosen by summed window mass.
- Per kept row and KV head, the pair stores one unit direction (the normalized sum of the two unit rows, slerp at
  t=.5) and each layer's norm, for K and for V. This is the MiniCache merge without its retention set.
- A merged pair-row costs one row plus four fp16 norms (8 B).
- The bytes saved buy a higher keep in every layer at equal total bytes.

No dictionary, low rank, KLT, rANS, replay selection or token-to-prototype map. #70 probed cross-layer *prediction*
of coefficients (layer step 8, conditional R² .28). It was never a lossy merge of adjacent layers.

## Full cost at 8B (per token, at 8k, c30_side's 36.21 B per kept (token, KV head))

36 layers; merging the 9 pairs of layers 18–35 makes the equal-byte keep 0.10 × 36 / (18 + 9 × 1.225) = **0.1240**.
- Bytes stay 0.10 × 288 × 36.21 = 1042.8 B, i.e. about **141×**, as keep .10 without merging.
- The question is only whether M has lower error than A.
- There are no new assets.

## Test

- Local CPU, Qwen3-0.6B, 2 threads.
- Documents 104 and 105, 30 held lookup lines each (the S1 documents). No fitting.
- Metric: P11's attention output and logZ SSE against the full cache.
- Arms: A (keep .10), E (keep .1333, a third more bytes, the ceiling for extra rows) and M (merged pairs, equal bytes
  to A).
- Also reported: the median K and V cosine between paired layers on kept rows.

**Gate, fixed before the run:** M output SSE ≤ 0.9 × A **and** M logZ SSE ≤ A.

## Result (local CPU, 2 threads, rc 0, 86 s)

Held SSE against the full cache relative to A, pooled over documents 104 and 105:

| arm | output | logZ |
|---|---|---|
| A keep .10 | 1.000 | 1.000 |
| E keep .1333 (more bytes) | 0.824 | 0.841 |
| **M merged pairs, keep .124, equal bytes** | **16.09** | **14.03** |

**Gate fails by a wide margin.**
- **Observed:** the median cosine between the same head's kept rows in adjacent layers is −0.04 to +0.04 for K and V
  in every pair (14–15 … 26–27), on both documents.
- **Suspected cause:** each layer projects the residual stream with its own K/V weights, so the per-head KV of
  adjacent layers live in unrelated bases. A shared direction is noise for both layers. The adjacent-layer similarity
  that MiniCache relies on does not exist in Qwen3's per-head KV.
- E shows that a third more rows is worth about 18% of output SSE here, so even a free merge could not have reached the
  bar by much.
