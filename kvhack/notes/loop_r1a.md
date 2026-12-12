# r1a. Row-scale entropy context on v10's coefficient stream (parent: official 663 k16v15)

Independent refinement session, branch `search/r1a-refine-663`. Parent = official submission 663
(`k16v15`: KVzap keep 0.20, per-head fixed KLT, K step 1.6 / V step 1.5, rANS, code commit `zd/loop@04ac21f`,
P 97.824839843, ratio 62.490472397). Nothing here is an official number: all measurements are CPU proxies on the
captured generic BF16 KV in `/home/nick/offload/autocache-search/captured/`, which the controller labels
calibration-only, not held-out.

## Decision before the run (prereg)

**Hypothesis H1.** v10 picks the entropy table of a coefficient from the *fitted* per-column spread only
(`group = clamp(round(2 log2(var_c^.5 / step)), -4, 20)`), so every row of a (layer, head, kind) shares one table per
spread half-octave. Rows differ in energy by more than a factor of two, so each table is a *scale mixture*: the
per-item table matches the marginal symbol distribution, not the distribution given the row's own scale. Sending a
cheap per-row scale class (1-2 bits/kept row) and adding it to the table id should shorten the coefficient stream
without touching the quantizer.

**Why this is not one of the falsified categories.** It is not a predictor (no cross-token/cross-kind model, so it
cannot duplicate c23's 9.8%), not a learned codebook/PQ, not a step/allocation change, not a selection change. The
reconstruction is bit-identical by construction: the same steps and the same rounding produce the same symbols; only
the frequency table used for each symbol changes. So the quality side carries *no* risk and the P of the candidate is
663's P by construction; the whole claim is a byte claim.

**Ceiling and bar.** For a scale mixture y = s·z with z Gaussian, the exact conditional entropy obeys
H(y | s) <= H(y), with equality only when s is constant; the gap is at most H(s) and vanishes as the mixture
components overlap. Measured on the captured rows, the claim is falsified if the ideal rate with a 2-bit row class
saves < 1.5% of the coefficient-stream bits, since the class flags cost 0.25 bit/kept row (~0.6% of the stream at
1.28 bit/kept element). The bar for building a codec is a >= 3% saving of total serialized bytes with a byte-exact
reconstruction test.

**Falsifiers, cheapest first.**
1. Measure the real byte split of the 663 operating point on the captured 4k KV (`KVH_LOG` + `KVH_DUMP`) so the
   claim is in serialized bytes, not nominal bits.
2. From the dumped symbols, compare the ideal rates H(sym | group) vs H(sym | group, rowclass) for 2 and 4 classes,
   and vs H(sym | group, layer). If the gap is under the 1.5% bar, H1 dies here and no codec is built.
3. Only if the gap passes: implement the context in a new solution file, check the decoded tensor is bit-identical
   to the parent's, and report the serialized-byte delta.

**Known limitations, stated up front.** (a) The captured KV has no hidden states, so KVzap's kept set cannot be
reproduced; the probe selects 20% of slots with a seeded random score, which is unbiased for per-row rate/distortion
statistics but is *not* the deployed subpopulation. (b) CPU proxy: no attention, no decode, so nothing here says
anything about P. (c) The ideal rates assume the item's empirical conditional distribution is free to transmit; the
real coder must pay for the extra tables, which is accounted separately.

## Round 1 (this file grows as the rounds land)
