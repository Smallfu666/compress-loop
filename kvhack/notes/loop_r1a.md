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

## Round 1 — the byte split of the 663 point, and H1 killed

Command (CPU, 30 s, no model): `python kvhack/tests/probe_r1a_bits.py build --out kvhack/out/r1a/assets.pt`
(14,749,134 B = the deployed 14.1 MiB head_all asset), then `dump` (4k) and the same inline on 16k. The probe runs
v10's own `compress()` with `KVH_KEEP=0.20 KVH_STEP_K=1.6 KVH_STEP_V=1.5`, the fitted head_all basis, and a seeded
random score (20 % of slots; unbiased for per-row rate statistics, *not* the KVzap subpopulation).

| part | 4k (n=4096) | share | 16k (n=16384) | share |
|---|---|---|---|---|
| archive (`torch.save` size) | 10,170,635 | 100 % | 37,110,475 | 100 % |
| rANS stream (words+states+tables) | 9,686,948 | 95.24 % | 36,184,250 | 97.51 % |
| mask | 147,456 | 1.45 % | 589,824 | 1.59 % |
| mu (+ s) | 148,608 | 1.46 % | 148,608 | 0.40 % |
| sink (4 tokens, 4-bit) | 146,653 | 1.44 % | 146,753 | 0.40 % |
| pickle framing | 40,946 | 0.40 % | 11,040 | 0.03 % |
| proxy ratio (orig/archive) | 59.39 | | 65.09 | |

Coefficient stream internals: 52.78 M symbols at 4k / 208.99 M at 16k, 86 distinct symbol values, 108 coded columns
per kept row (of 128), **escapes 0**, frequency tables 1.4 kB (4k) / 2.4 kB (16k), rANS states 4 B per stream with
`streams ≈ n/3000` (65,536 B at 4k, 262,144 B at 16k = 0.7 % of the stream at both lengths).
`rel_k = 0.00459`, `rel_v = 0.1377` (v10's own `KVH_LOG` accounting, error over *all* columns including the ones the
cutoff drops).

**Finding 1 — there is no free rate inside the entropy coder.** The exact empirical `H(sym | group)` over the item is
1.4576 bit/symbol = 9.617 MB, i.e. the real stream is within **0.7 %** of the marginal entropy the group id defines.
No escapes, no table bloat. Every remaining coefficient-stream bit has to come from a *better context*, not from a
better rANS.

**Finding 2 — H1 is falsified.** Ideal rates from the dumped symbols (4k, 52.78 M symbols):

| context | bit/symbol | vs baseline | side bits needed | net |
|---|---|---|---|---|
| group (baseline) | 1.4576 | — | 0 | — |
| group + row-scale class (2/8) | 1.4338 (8 cls) | −1.63 % | 3 bit/row = 182,747 B = 1.80 % of archive | ≈ 0 % |
| group + layer | 1.4558 | −0.12 % | 0 | −0.12 % |
| group + row class + layer | 1.4286 | −2.00 % | 3 bit/row | ≈ −0.2 % |

The row-scale mixture gain is real but the flag costs *per row* while the gain is *per symbol* (128 symbols/row), so
the two cancel: 3 bits/row = 0.0234 bit/symbol against a 0.0238 bit/symbol gain. Below the 1.5 % bar and far below
the 3 % build bar, so no codec was built. Only a *free* (decoder-derived) scale context could pay, and the
interleaved-rANS layout makes the useful ones (same-row prefix, same-slot other kind) either unavailable or c24's
territory.

**Finding 3 — the "code more columns" family is empty at this step, arithmetically.** A dropped column (fitted
spread `v < step/4`, v10's `BIN_LO=-4`) already reconstructs to 0 with distortion `v² ≤ step²/16 = 0.0625 step²`,
which is *below* the `step²/12 = 0.083 step²` a coded column pays. Coding it at the same step would cost
`log2(v·√(2πe)/step) ≈ 0.05` bit and *raise* its distortion; coding it at a finer step (Δ/8) buys 0.061 step² for
3 bits = 0.02 step²/bit, while the global step knob buys 0.1 step²/bit (halving the step adds ≈68 bit/row and cuts
D from ≈9 step² to ≈2.7 step²). The global knob is 5× more efficient, so per-column refinement, sparse patches and
"more coded columns" cannot pay at keep 0.20 / K1.6 / V1.5. That is the same wall c17/c19 hit from the quality side.

**Finding 4 — the only quality-neutral rate left is the per-item side information**, 4.35 % of the 4k archive and
3.1 % of the 16k one, and it is *not* amortised by longer contexts. Measured ceiling for each item, all bit-exact
(the reconstruction is unchanged, only the container is):

| change | 4k | 16k | risk |
|---|---|---|---|
| mask → entropy-coded bitmap (`H(0.2)=0.72` bit/slot vs 1) | −0.40 % | −0.44 % | none |
| rANS `streams` halved (`n/6000`): states 4 B/stream | −0.35 % | −0.36 % | none, 2× Python steps |
| mu as int8 + one fp16 scale per (layer, kind, head) | −0.70 % | −0.20 % | bias 1 % of the quantisation noise |
| 4 sink rows through the main rANS path instead of 4-bit | −0.90 % | −0.20 % | sink fidelity, needs an eval |
| **sum** | **−2.35 %** | **−1.20 %** | |

At the official mix that is ratio 62.49 → about 63.3-63.6 with P unchanged, i.e. a real but modest Pareto step that
must be confirmed by the controller. This session had no candidate codec to freeze: the two zero-risk edits above
(mask, streams) are one-line-ish each but were not built inside the round's wall clock, and the mu/sink edits move
reconstruction and therefore need a Dev Eval before they can be called a Pareto point.

## What the next round should do (request to the controller, no GPU spent here)
1. Build `v13` = v10 + (mask entropy coder, `streams=n/6000`, mu int8) and a CPU test that the decompressed K/V are
   bit-identical to v10's on a captured 4k/16k slice; expect −1.45 % archive bytes at 4k and −1.0 % at 16k with the
   parent's exact P. This is the only strictly-dominant move found.
2. Only then spend one Dev Eval on the sink row (-0.9 % at 4k), which is the one part that changes reconstruction.
3. Do not re-open row-scale contexts, more coded columns, sparse patches, per-layer tables or a finer rANS: all four
   are bounded by the numbers above.

## Limits of this round's evidence
Captured generic KV, random 20 % selection (not KVzap), no attention, no decode, so nothing here is a P claim and
nothing here is official. The 0.7 %-of-entropy statement is for the item's *empirical marginal* given the group id;
it does not bound a conditional coder. The overhead shares are exact for the captured items and will differ on RULER
/MRCR items only through `n` and the kept fraction.

## Round 2 — v13: the bit-exact part of that ceiling, measured on the real capture

`solutions/v13.py` is v10 with exactly two container changes and nothing else:
1. the keep mask goes through the same interleaved rANS (one table, alphabet {0,1}) instead of one raw bit per slot;
2. the rANS interleave width is `n/6000` instead of `n/3000`, halving the 4 B final state per stream.

Both are decoder-side self-describing (the mask stream carries its own `rows`/`n`; `decode` derives the stream count
from `states`), so no header field was added.

```
python kvhack/tests/probe_r1a_bits.py compare --assets kvhack/out/r1a/assets.pt                        # 4k
python kvhack/tests/probe_r1a_bits.py compare --assets kvhack/out/r1a/assets.pt --captured generic16k.pt
python -m unittest kvhack.tests.test_v13 -v
```

| item | v10 archive | v13 archive | saving | mask part | rANS part | decoded K/V |
|---|---|---|---|---|---|---|
| captured 4k, keep .20, K1.6/V1.5 | 10,170,635 | 10,107,137 | **0.624 %** | 147,456 → 107,148 | 9,686,948 → 9,662,362 | **bit-identical** (108/108 tensors) |
| captured 16k, same | 37,110,475 | 36,852,417 | **0.695 %** | 589,824 → 428,794 | 36,184,250 → 36,085,834 | **bit-identical** |

The mask part lands on the predicted `H(0.2)=0.72` bit/slot (107,148 B measured against 106,348 B ideal, i.e. the
rANS is 0.75 % above the entropy). The rANS part moves less than the 32,768 B the halved state table should save
because fewer streams flush a little more per stream (4k: states −32,768 B, words +8,182 B). Compress and decompress
time did not grow (4k: 8.6 s → 9.6 s compress, both on this CPU).

Because decompress returns the same bytes for the same archive, the candidate's P is 663's P by construction; the
claim is only about serialized bytes. What it does *not* yet have: a packed `compress.py`. `tools/pack_v10.py`
hardcodes `solutions/v10.py`, so packing v13 is a shared-tool change and is left as a request below.

Candidate: `kvhack/solutions/v13.py` sha256 `a2ae051beae2bf89eba7df4d0be27151e8e5a00102e3a20a7246ca08067f2ca7`;
assets unchanged from the parent lineage (`kvhack/out/r1a/assets.pt` sha256
`3164217bd61745a264b4fbf2ec7f3154cc777c75942e2a3eb6fe7751845dca24`, 14,749,134 B, built from the captured
`klt_v1.pt` + `assets_kvzap.pt` by `pack_v10.py`'s own `quantise`).

### Request to the controller (no GPU used by this session; 0 SU, 0 of 3 dev evals)
1. Allow `tools/pack_v10.py` to read a named solution (or pack `v13` the same way) so the artifact can be frozen;
   then one Dev Eval confirms the packed candidate reproduces 663's P with ratio 62.49 → ~62.9 (4k) / ~62.9 (16k).
2. Next rate step, in order of value per risk: mu as int8 + one fp16 scale per (layer, kind, head) (−0.70 % / −0.20 %,
   moves reconstruction by ~1 % of the quantisation noise, needs an eval); then the 4 sink rows through the main rANS
   path (−0.90 % / −0.20 %, needs an eval); then nothing else in this file.
