# Channel-mixed K precision

Status: CPU implementation and review iteration. No GPU quality, ratio or official-submission result yet.

## Review history and corrected implementation

Initial `c0540b2` was rejected by an independent DeepSeek review. The decisive issue was real: channel importance had
been computed on raw K but indexed after mean removal and Hadamard rotation, making the selected channels essentially
unrelated. Tests that merely called the helper on the original coordinates did not catch that mapping error.

Follow-up `897a4ec`, with review-requested reproducibility cleanup finalized in `9ae33ef`:
- computes channel order after mean removal/Hadamard, in the coordinates actually quantized;
- replaces only K bits while preserving V bytes, selection counts and masks;
- adds active-artifact `channel_profile = {mode, split=[16,112], tiers=TIERS}` and rejects mismatches/missing metadata;
- rejects invalid selected-row counts and non-permutation channel orders before decompression;
- uses stable channel ordering and a single `CHANNEL_SPLIT` constant;
- preserves default/off byte identity with v6;
- gains direct tests that recompute the artifact's order from the model cache, check metadata mismatch, and reject
  bad counts/order, rather than relying on an undifferentiated global correlation.

Full suite at this revision: **50/50 CPU tests, 8.434 s** with two CPU threads. These are structural contracts, not
model P, ratio or timing evidence. The second independent review returned **GO only for a two-config structural
smoke**, not for an unbounded dev sweep. Its synthetic-Gaussian estimate found only a small top-profile energy gap and
about 0.45% relative-reconstruction-error difference between RMS and the fixed shuffle. This is a warning about
experimental power, not measurement on our model, and must be checked with a small in-protocol delta before spending
client-level SU. The off path retains compatibility with the original v6 bytes and therefore has no explicit codec
metadata; each off artifact must be read with its recorded matching configuration, not assumed to self-validate under a
different K/V bits setting.

## Experiment preregistration (#28)

Question: does assigning K4 to the 16 highest-RMS channels and K2 to the other 112, per layer/head in the actual
quantization coordinates, improve the current KVzip+ global point over uniform K2/K3? Does it beat an identical
content-independent position permutation, which is the only nominal matched-profile control?

Claim ceiling: one locally scored comparison on the Qwen3-8B agnostic dev protocol. Hidden-set P, official P, top-team
method identity, general channel importance and RTX 5090 behavior are explicitly outside the initial claim.

### Frozen base and arms

- base K3/V2 and alternative K2/V2: `solutions/v9_channel.py` with `KVH_CHANNEL=off`. These do not incur channel
  metadata and provide uniform quantizer comparisons.
- channel-RMS: `KVH_CHANNEL=rms`, one `0.125:3/2` tier; the tier K's 3 bits are replaced by 4/2 according to the
  profile. V remains 2-bit.
- same-profile shuffle: `KVH_CHANNEL=rms-shuffle`, same 16 K4 positions but the computed permutation is
  `i -> 37i mod 128`, independent of K. This is a deterministic profile-control, not an estimate of random variance.
- All three active/control comparisons use KVZIP+, global scope, pool 1, full denominator, f32 scoring, no anchor,
  Huff and no RMS8. The keep remains 0.125 only for the initial comparison; a random/anonymous harness-side baseline
  for each item is supplied separately. No MIX, other channel widths or LZMA changes are allowed in this wave.

The saved reference is A's existing KVzip+ global result (`230c331`: dev 78, K3/V2, pool 1, P 97.3, R 50.75,
provisional). Reuse is allowed only after exact item hashes and protocol match. Otherwise the base must be rerun with
the experiment's full environment; do not compare partial rows as if complete.

### Sequential gates

1. **Independent review, then a two-candidate smoke.** Identity reference plus base K3/V2 versus channel-RMS only.
   Length 4096, `niah_multikey_3,cwe`, per-task 1, skip 0, seed `kvh`. Allow another 10 SU job maximum. PASS requires
   every arm to produce both rows with matching identities and masks, finite values, actual config logs, complete
   artifacts and four timing fields. Missing rows, hook leaks or bad metadata are VOID, not a method-negative result.
2. **Paired dev**: base, K2, channel-RMS and channel-shuffle. Reuse a valid existing base/reference; never force a
   new eight-arm sweep. Use all 78 `skip 0` items and their pinned data/model revisions. Nominal profile equality is
   not actual byte equality: report the absolute difference between RMS and shuffle artifacts; within 1% is required
   for a nominal-matched-byte interpretation.
3. **dev2 only for a winner or equivocal signal**: second item split `--skip 2`, same config, no further tuning.

### Criteria

- Structural fail-closed: mismatched identities/masks/channel profile, non-finite values, missing artifacts, a wrong
  module or environment, or unavailable raw logs means INVALID, not a negative experiment.
- Main field: aggregate ratio = summed original bf16 bytes / summed `torch.save` bytes, with channel metadata,
  ordering overhead and actual compression overhead included. Never infer it from the nominal bit average.
- Also report score sum/P against the identity baseline, binary flips separately from graded changes, per-task and
  per-length losses, peak GiB, and all four `t_*` fields per arm. Max_t and SU are required in the note.
- **Preliminary win**: RMS improves overall ratio while local P is at least 97, and RMS dominates the same-profile
  shuffle in the P/ratio tradeoff. Binary net flips below +2 is a null result; +2/+3 replicates, while +4 supports
  the comparison rather than an isolated item. No sweeping channels for a threshold.
- **Candidate gate**: dev2 P at least 97, ratio not worse than the base and no unexplained whole-task collapse. A
  candidate that trades away this margin is not sent just for the higher ratio.
- **Drop**: smoke structurally fails twice; RMS does not beat the same-profile shuffle or K2 enough to justify its
  overhead; or P loses the usable margin. No MIX, other permutations or compensation by unrelated compressors.
- Timing: record H200 times and peak memory; no RTX 5090 latency claim without measurement. For 16k comparisons use
  the shared conservative rule (four times worst GPU-stage time plus measured CPU encode/decode time < 50 s), not an
  average speed claim from a single run.

## Smoke execution: structural pass, mixed small effect

Job `1011359` used tree `6572874` and completed with marker rc 0 after 97 allocated seconds (1.62 SU). The exact
2-config smoke has matching two-row identities, masks and layer-kept counts, active profile metadata, configs with
`channel=off|rms`, finite outputs and no hooks. Baseline/RMS ratios 50.26/56.00 across the same two items (+11.38%),
with saved bytes falling 10.25% (the artifact including profile overhead, not a nominal-bits estimate). Base total P
was 100, RMS total P was 95: both scores were unchanged on niah_multikey_3, while cwe fell from 1.0 to 0.9. This N=2
effect is not an adoption or drop decision and is consciously not extrapolated to dev2 / official behavior. Peak
allocated memory was 18.35 GiB in both arms; the slowest H200 item in this smoke took 7.53 s (base) versus 6.36 s
(RMS), but no interleaved timing test was done.

This proves the new path runs through the real agnostic harness and that it can move actual bytes in the intended
direction. It has not tested whether RMS assignment beats the same-profile shuffle, uniform K2 or its own quantization
noise. The shared w2 global table and new oracle show the remaining bottleneck is a small number of non-monotone qa
items, so the ratio improvement alone is insufficient reason to propose a candidate.

## Full-dev execution: three complete arms, two missing arms

Job `1011399` reached its registered 30-minute cap with marker `exit_status=75` after 1,512 allocated seconds
(25.20 SU). The entry gate then prevented `rms` from starting with less than 15 minutes remaining; `shuffle` was also
never started. These are missing measurements, not method failures. No retry of the full four-arm plan is allowed.

Complete 78-row results:

| arm | P | aggregate ratio | worst total H200 s | peak GiB |
|---|---:|---:|---:|---:|
| uniform K3/V2 (`off125`) | **97.305** | **50.749** | 21.31 | 23.55 |
| uniform K2/V2 (`off2`) | **79.963** | **62.120** | 21.95 | 23.55 |

K3 per-length P values are 98.54 / 95.10 / 98.33; K2 is 84.58 / 77.93 / 77.41. K3 substantially reproduces A's
97.3 / 50.75 on the first split with independent identity (baseline sum 72.3667). K2 is not a usable shortcut for
ratio, so it becomes a required lower-quality/economy reference, not an eligible candidate. No claim about RMS or
shuffle follows because those artifacts were never produced.

If allowed after the official 361/339 results, the only continuation is a separate job for the two missing arms, with
the same code/config and new time margin. Reuse the complete identity, K3 and K2 rows outside the job for both P and
paired accounting; do not burn another three model invocations just to regenerate the controls. Any dev2 still needs
actual candidate evidence and will not follow automatically.

## Final result: channel-RMS rejected

Missing arms completed with marker rc 0 after 1,233 allocated seconds (20.55 SU). Across smoke, partial dev
and missing arms the direction spent **47.37 SU**, under its 60 SU cap. All four arms have complete 78-row data.

| arm | P | ratio |
|---|---:|---:|
| uniform K3/V2 | 97.305 | 50.749 |
| uniform K2/V2 | 79.963 | 62.120 |
| channel-RMS 16xK4 + 112xK2 | 84.477 | 56.891 |
| same-profile shuffle | 81.829 | 56.812 |

RMS versus shuffle saves 0.1397% fewer bytes, validly inside the nominal matched-profile threshold. RMS is +2.649 P
points over shuffle, but that is nowhere near a rescue of its 12.83-point loss to uniform K3. Its 16k performance is
72.66 versus the K3 baseline's 98.33; multikey_3 is 33.3 versus 100. A small smoke ratio gain does not survive to a
candidate, and equivalent-byte ratio gains are not enough to delegate this to dev2.

Decision: **DEAD**. No more permutations, wider channels, MIX or dev2. This evidence says this particular RMS profile
costs too much retrieval quality; it does not prove all channel-mixed compression impossible. The ratio target above
56x is not an excuse for losing usable P. Uniform K2 is separately excluded despite its 62.12x ratio. Full data,
per-task length losses, and raw accounting live in `runs/B/channel-dev/` (`analysis.json`, `final_manifest.md`).

### Budget

At most 60 SU for the entire direction, including smoke, dev and only a warranted dev2. Existing baseline/reference
rows should be reused wherever compatible. If a required rerun would break this cap, stop and request direction rather
than silently exceed it. Same configuration failure twice stops submission. All raw outputs go under `out/` and then a
manifested shared run directory; no test/hidden data or official-run parameters enter tuning.
