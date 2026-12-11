# Lossless entropy first, then measured RMS8 (#33)

Status: first LZMA smoke failed descriptively and fixed; structural review required before retry. Parent is `research/kimi-lead`.

## Instrument failure and repaired decoder

Job `1012473` exited rc 1 after 89 allocated seconds (1.48 SU) on its first LZMA item. The packed symbol stream
uses a dict wrapper when raw LZMA2 wins. For a 3-bit sign plane, its raw byte payload is a 1-D tensor while
`unpack_bits` expects a two-dimensional `[1, bytes]` tensor. `decode_codes` therefore raised
`IndexError: tuple index out of range` and the candidate output stayed empty. Empty identity and Huff files confirm
this happened only on the new coder, so empty LZMA output cannot be interpreted as a method-quality result.

Local reproduction used a deliberately repeated sign code to exercise the wrapper. Both v6 and v9 failed identically
before the change. Commit `2703cc1` changes only dict-wrapped sign plane decoding to `reshape(1, -1)`; raw-sign and Huff
paths, their artifact bytes and output tensors are unchanged. The regression explicitly asserts that this wrapper is
used and that full code values roundtrip in both files. Complete suite after the correction: **51/51 tests pass in
8.625 s**, two CPU threads. It includes coder cases that previous smoke iterations had skipped because LZMA did not win
on those particular payload shapes. A new adversarial review must precede any retried structural smoke.

## Valid structural smoke on 2026-12-11 (`1012643`)

Independent DeepSeek review returned GO on the decoder fix (`2703cc1`), including special paths for real dict-wrapped
sign planes. A fixed smoke from tree `18bedf4` completed with marker rc 0 in 107 allocated seconds (1.78 SU):
- Both dev item predictions are **byte-for-byte identical** to the uniform Huff baseline, using K3/V2, global KVzip+,
  pool 1 and `CHANNEL=off`. There are no incomplete records, and complete-mask counts and logic are preserved.
- Aggregate ratio is 50.259 for Huff versus **52.451 for raw LZMA2** (+4.36%). Saved bytes drop **4.179%**, clearing
  the preregistered >=3% threshold rather than merely estimating entropy benefits. This is currently the right kind of
  win: identical quality, fewer bytes.
- H200 peak is 18.35 GiB in both configurations. Nevertheless the slowest LZMA item took 10.55 seconds (vs 7.53 Huff).
  Its compression+decompression takes 3.95 s on niah_multikey and 5.20/0.45 s on cwe. The conservative 4x item-time
  rule plus mean CPU codec time is 47.18 s at 4k, below 50 s but not a 16k or 5090 guarantee. Full-dev measurements
  remain necessary before proposing this as a submission candidate, and RMS8 is still not switched on.

These results repair the earlier instrument crash rather than hiding it. The earlier `1012473` rc 1 run stays a
failure, not an artificial negative-quality result. No new candidate needs external model weights or dataset assets.

## Full-dev continuation: partial because of time entry gate

`1012682` ended rc 75 after 915 allocated seconds (15.25 SU). Identity and Huff each contain 78 complete rows
(P 97.305, R 50.749). The baseline therefore remains valid. However, LZMA never reached its first item:
 its 15-minute remaining-time gate fired before any output was written, so there is no full-dev prediction
comparison, no complete 16k timing and no byte result. This is an instrument/time-gate outcome, not
evidence that unbounded LZMA fails or passes. The 4k smoke is not to be upgraded into a production claim.

## Dedicated 16k timing (`1012897`): bytes valuable, production time-gate failed

The dedicated 16k comparison completed marker COMPLETED in 184 allocated seconds (3.07 SU). Both item hashes,
protocols, performances and prediction strings match Huff exactly: `niah_multikey_3` is 1.0 with cwe 0.9 in both
arms; aggregate ratio is 54.26 with raw LZMA2 versus 50.26 Huff (**+7.94%, equivalent saved bytes**).
This confirms the small path works on the longest tasks, not only on toy bytes. The non-identical byte savings widened
from 4.179% at 4k to 7.94% at 16k.

The total wall constraint is explicit: max LZMA item total is 32.18 s. `4 × maximum(t_total) + mean(t_compress +
t_decompress) = **155.49 s**, exceeding the 50 s conservative time budget even though one H200 cold item alone is
under 60 s. LZMA compression alone dominates this increase (23.97 and 25.68 s on the two 16k inputs), as opposed to
14.48 and 15.31 s using Huffman. Decompress is 1.81 and 2.09 vs 0.36 s; decode is roughly the same. Peak
allocation is 23.55 GiB, comparable to the other codec arms, so no memory reclamation trick applies.

Conclusion: the raw LZMA2 data path and byte savings are real and lossless on the two validated long items, but the
production clock is the hard blocker unless cheaper filters/configurations are attempted. No candidate is renamed
based on this result and #33 stops locally rather than spending overcome slots on less favourable presets or extra
passes. No RMS8 switch, dev2 or full leaderboard submission is contemplated. Re-open only if the 60 s/30 s timing
budget can be proved on the actual evaluation device and dataset. Gate choices cannot replace actual measurements.

## Preregistration

The following preregistration was ready before any structural smoke and remains unchanged except for explicitly documented repair scope. Parent is `research/kimi-lead`.

## Question and preregistration

Can raw LZMA2 preserve the same quantized K/V while reducing actual `torch.save` bytes by at least 3% at the
current KVzip+ global K3/V2 point? If yes, what additional ratio does LZMA+RMS8 buy, at what quality cost?

Control: `solutions/v9_channel.py` with `KVH_CHANNEL=off`, KVZIP+, global scope, K3/V2 at keep .125, pool 1,
full denominator, f32, no anchor, rotation/centring/Lloyd enabled, and no other codec changes. This controls the same
selection budget and counts. It is not a channel-RMS experiment, and active RMS profile mode must stay off for the
uniform baseline if they are ever combined in the future.

Two independent steps:
1. **LZMA only:** `KVH_ENT=huff` vs `lzma`, all other settings identical and `KVH_RMS8=0`.
2. **LZMA+RMS8:** only if LZMA has both a byte advantage and acceptable cost. `KVH_RMS8=1` is separately accepted
   or rejected rather than silently merged with step 1 because a lossless entropy step works.

## Sequential gates and evidence

- **Smoke:** identity + Huff + LZMA, 2 items at length 4096 (`niah_multikey_3,cwe`, per-task 1, skip 0, seed `kvh`).
  Validate full item hashes, same masks/counts, finite outputs, coder config and actual torch.save output. Compare
  every prediction and note exact byte counts. A prediction change means a real failure to investigate, not a free
  lossless claim. Prediction equality on 2 items does not prove equality of all K/V on all items.
- **Full dev:** only as needed, 78 items on the same protocol/model/data (`--skip 0`, three lengths). Use existing
  uniform K3/V2 reference only after matching identities and protocol, but keep its identity baseline available for P.
  Optional dev2 only if a winner exists or the decision is equivocal. No extra C/D sweeps and no test/hidden set.
- **Strict LZMA win:** byte reduction ≥3% over aggregate baseline, all compared K/V or evidence-backed losslessness,
  and acceptable time/memory. The earlier small-model -5.1% and RMS8 -0.9% figures are only priors, not this answer.
- **RMS8 decision:** compare P and graded/binary task losses separately against LZMA alone. No statement that it is
  mathematically lossless just because decoding succeeds. Do not accept a ratio gain that removes the usable margin.
- **Timing/memory:** report all `t_*`, max_t and peak GiB, especially 16k. The shared conservative criterion is
  4× worst GPU-stage time plus measured CPU compress/decompress <50 s, unless a real 5090 measurement supersedes it.
  If LZMA is outside this gate, abandon it even at excellent compression.

## Budget and stop conditions

At most 25 SU total. Small smoke, 10 SU cap; full dev / dev2 only after one structural pass. Missing rows, artifacts or
protocol differences are VOID-INSTRUMENT rather than an experimental negative. Same configuration fails twice and the
run stops. No new dependencies, new framework, GLM or public-30 / test tuning. No official upload without separate
candidate review and an owner decision.

Results need commit, complete config, split/item count, P, aggregate ratio, task / length breakdown, max_t, peak GiB
and SU. Once a candidate exists, bake one frozen file and record its sha256 plus an independent DeepSeek review rather
than selecting a directory under development.
