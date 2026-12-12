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

## Result: screen (local CPU, 2 threads, rc 0; scan 427 s, total 638 s)

**Scan, seed 201.** Mean log-probability of the correct code: full −0.11, short memory everywhere −16.65.
- **One layer short, all others full:** only layer 11 matters much (−2.27 nats). Next come 21 (−0.61), 14 (−0.48),
  12 (−0.25), 16 (−0.24) and 19 (−0.22); every other layer is within ±0.1.
- **Only one layer restored from all short:** the best are 21 (+1.69), 19 (+0.87), 24 (+0.71) and 20 (+0.67). Nothing
  comes close to closing the 16.5-nat gap.
- Fixed necessity order: 11, 21, 14, 12, 16, 19, …

**Greedy, seed 202:**

| arm | rows | `torch.save` bytes | hits |
|---|---|---|---|
| full | 344,736 | 176,520,571 | 19/20 |
| S (all short) | 15,232 | 7,852,327 | 1/20 |
| L2: layers 11, 21 full | 38,768 | 19,900,077 | 1/20 |
| U2: attention mass, equal rows | 38,752 | 19,941,351 | 1/20 |
| L4: layers 11, 21, 14, 12 full | 62,304 | 31,947,827 | 2/20 |
| U4: attention mass, equal rows | 62,272 | 32,030,311 | 1/20 |

**The gate fails**, so there was no verification run.
- **Observed:**
  - Retrieval is redundant to single-layer loss but needs many layers jointly. No one or few full layers restore it.
  - At these rows (11% and 18%), the layer split and attention mass are equally broken.
  - The split saves only the index bytes: 0.2–0.26% in `torch.save`.
- **Suspected cause:**
  - The copy path runs through many layers at once (layer 11 locates, later layers carry), so starving the rest
    breaks it.
  - On this 0.6B task, every selector at ≤ 20% rows is at the floor (1–4 of 20). This proxy cannot rank selectors at
    the contest's operating point; the 8B gets P ≈ 97 at keep .20.
