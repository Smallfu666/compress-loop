# S4: which layers need the original positions; can the rest live on a short memory? (CPU, Qwen3-0.6B)

**Question.** This is a causal upper bound with an oracle ranking, not a selector tweak. If only a few layers need to
read the old positions and every other layer can read just sinks plus the last 64 positions, then whole layers can
drop to a short memory, which costs no position index and almost no rows. The bytes would go to the few layers that
retrieve.

**Arms.** Masked reads; prefill is unmasked.
- **full:** every prefix row.
- **S:** short memory everywhere (4 sinks + 64 recent rows).
- **L_r:** the r most necessary layers read every row; the others read short memory only.
- **U_r:** every layer and head keeps rows by window-query attention mass (`p11.select`), at exactly the total row
  count of L_r. This is the equal-bit control.

**Necessity ranking.** Measured once, on scan seed 201, by teacher forcing: the drop in the mean log-probability of
the correct code when only that layer falls back to short memory. The gain from restoring only that layer from S is
also printed. The ranking is then fixed.

**Task.** S3's registry (40 vault → 6-digit code relations); the full model answered 39/40 there. 20 greedy
questions per document; a hit means the code appears in 10 new tokens.

**Bytes.** Rows are equal by construction. A naive archive (fp16 kept K/V, plus int16 positions for every layer that
is not complete) is written with `torch.save` per arm, so the real byte gap, including indices, is reported.

**Relation to earlier work.**
- #35 and #81 spread keep fractions smoothly across layers; #81 is dead.
- #97 allocated keep and step per head.
- #113 N7b replaces *head groups* with a short window and is being run there.
- This is a layer-granular full-or-short split with an equal-row control.

## Gate, fixed before the run

- **Screen** on seed 202: for r = 2 or 4, L_r hits ≥ U_r hits + 10 points.
- **Verification** only if the screen passes: unseen seeds 203 and 204 with the same rule and the ranking from 201.
