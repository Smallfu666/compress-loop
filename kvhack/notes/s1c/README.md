# S1c: S1's refill without embedding, weights or token ids in the decoder (CPU, Qwen3-0.6B)

S1 (#123) refilled evicted rows from token ids through the model's embedding matrix, which `decompress` may not use.
Here:
- **Encoder:** per token, the document's own layer-0 pre-RoPE K and V of all KV heads, projected on a fixed r-dim
  basis and quantized to 4 bits per dimension. Each dimension's step is 3 sd / 7, sent as one fp16 per dimension and
  document. These bits are counted.
- **Decoder:** the basis and a per-layer ridge map from the quantized latents of the token and its 3 predecessors to
  pre-RoPE K and V, then RoPE. It fills every evicted row; kept rows (keep .10) are exact as in S1.
- **Fitting:** basis and maps are fitted only on public calibration text, Python standard-library docstrings of 16
  modules (3 chunks, about 7k tokens).
- **Held documents** are of other kinds: P11 synthetic records 104/105 with 30 lookup lines each, and 2 docstring
  chunks from 16 other modules with their next 30 lines.

**Relation to earlier work.** The fill is a fixed linear map of a 64-dim latent window, so it is close to a low-rank
code.
- #40 and #114 code *every* row with a shared basis at rank 1400–2250.
- Here only evicted rows are synthesized, from a 4-token window of a rank-64 layer-0 latent. Kept rows stay at v10
  precision.

If this is judged a repeat of #40/#114, stop it there.

## Cost at 8B (per token, at 8k)

| part | bytes |
|---|---|
| kept rows, keep .10 at c30_side's 36.21 B | 1042.8 |
| latent, 64 × 4 bits | 32 |
| scales, 64 fp16 per document | 128 B per document, ≈ 0.02 |
| total | ≈ 1075 → **137×** |

**Assets** at 8B (fp16): basis 2048 × 64 (0.26 MB) plus maps 36 × 257 × 2048 (37.9 MB).
- v10's `assets.pt` is already 96.1 MiB of the 100 MiB cap (P19), so this does **not** fit beside v10's assets.
- It would need v10's assets cut or the maps shrunk. This is unresolved.

## Gate, fixed before the run

Z64q4, pooled over all 4 held documents: output SSE ≤ 0.8 × drop **and** logZ SSE ≤ drop, **and** each kind's output
SSE < drop.

Also reported:
- Z64 unquantized;
- Z32q4 at 16 B/token.
