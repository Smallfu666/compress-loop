# E2-kill: the low-rank residual is not concentrated on tokens

CPU only, 0 GPU, 0 SU. Input: `generic4k.pt` (public calibration capture, not held out) and `klt_v1.pt`.
Full numbers: `~/kv-search/ds/reports/latent_e0e2.json`. Code: `~/tmp/ds-e0e2/{e2_kill,e0_budget}.py`.

**Question.** For `X ≈ Z·Bᵀ + S`, can a sparse patch `S` over a few tokens absorb the error a rank-r body leaves
behind? Only if that error is concentrated on those tokens.

**Answer: no.** At every rank a 130× archive can pay for, the top 1% of body tokens holds 1.5–1.9% of the
residual energy (1% would be perfectly uniform), Gini 0.08–0.28. The axis is dead, in all four settings tested.

| rank | rel. residual | top 0.25% | top 0.5% | top 1% | top 2% | Gini |
|---|---|---|---|---|---|---|
| global, lr0 coords, r=1400 | 5.7% | 0.35% | 0.69% | 1.35% | 2.6% | 0.10 |
| global, r=2250 (4 bit budget) | 2.3% | 0.38% | 0.75% | 1.48% | 2.9% | 0.17 |
| global, r=2800 (lr0 default) | 1.1% | 0.49% | 0.96% | 1.89% | 3.7% | 0.28 |
| per-head 128×128, r=8 (2 bit budget) | 59% | 0.42% | 0.81% | 1.57% | 3.0% | 0.11 |

The fixed `klt_v1` bases truncated to their top-r columns give the same table (1.48–1.57% at r=8), so this is not
an artefact of using an oracle per-item basis. Truncation is in each codec's own coordinates (K de-RoPE'd,
per-head demean/scale), computed exactly from the small Gram in float64.

**Two arithmetic facts that matter more than the table.**

- `r=4096` cannot be measured: the truncated matrix is 3964 × 73728, so rank 3964 is already exact and its
  residual is 0/0. For the deployed per-head form the row is 128 wide, so rank ≤ 128 and a 130× archive buys
  **rank 7**, which leaves 59% of the energy as residual — that form is dead on arithmetic alone.
- A patch is priced per *token*, not per error: one token is 73,728 numbers. At Z's own 2 bits/dim, patching 1% of
  tokens costs 737 KB and removes 0.034% of the total energy; the same bytes buy +720 rank, which removes 1.39% —
  **41× better**. At bf16 a 1% patch is 5.9 MB, more than the whole 130× archive.

Also not block-sparse: the top 1% of the 576 (layer, kind, head) blocks holds 1.2–1.6% of the residual.

**What this does not kill.** The low-rank body. At 130× the global latent at r=2250/2-bit costs 2.30 MB + 0.30 MB
metadata = 232×, so bytes are not the limit — #40's failure is a quality failure. The number that should decide the
next step: v10 keeps 20% of tokens at 1.17 bit/symbol = 8.5 MB (my bit accounting implies 71×, the notes measured
62.5×, so the accounting is sound), and to fit 130× it would keep **10%**. A latent that keeps 100% of tokens at
2 bits and 2.3% residual energy is affordable; whether it survives P is untested and #40 says energy kept does not
predict P (95.5% kept → MRCR 63.5, while v10's 0.6%/2.7% quantisation residual → P 97.8).
