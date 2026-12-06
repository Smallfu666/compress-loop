---
name: compression
description: >
  Starting knowledge before choosing a compression idea: where this repo's score comes from, what the baseline codec is
  and what it scores, what was measured about quantisers, entropy coding, metadata and damaged streams (with the
  setting each number came from), and the numpy rANS reference in refs/kv/rans.py. Use when picking a try on the
  practice KV task or on any lossy tensor or lossless coding task.
---

# Compression: where the gain is

Every number is marked with its setting. **[here]** = measured on this repo, practice task, `dev` split, CPU, commit
594ea65: Qwen3-0.6B, 256-token prefix, 6 texts. **[R]** = measured in an earlier project with its own codecs, Qwen3-8B and
Llama-3.1-8B, 512-token prefix — not re-run here. **[idea]** = untested suggestion, not a fact.

## 1. The score, as arithmetic

`score = raw / (packed + non-.py files in solution/)`, `raw` = 2 bytes per value. So a code of b bits per value scores
about `16 / b`: 8 bits → 2.0, 4 bits → 4.0, 2 bits → 8.0. Halving the bits doubles the score; the coder only moves the
fraction it squeezes out. `.py` code is capped at 200 kB and is **not** in the denominator, so a table inside a `.py` is
free — but 200 kB against ~83 MB of packed bytes is 0.2%, not the lever it looks like.

## 2. The baseline, and what it leaves

**[here]** `solution/codec.py` is int8 with one float16 scale per (layer, key/value, head, channel), then zlib level 6,
a 20-byte header. At 594ea65 it scores **2.1220**, mean dNLL 0.00070, worst 0.00800, and packs **83,017,173 bytes, the
total over the six dev texts** (13.84 MB each, 7.54 bits per value; one text is ~13.8 MB, not 83 MB), encode 0.44 s,
decode 0.36 s. Int8 with no coder is exactly 2.0, so zlib bought 6% — close to the earlier finding:
**[R]** entropy coding over int8 saved only 4-8%. The gain is in the transform and the quantiser, not the coder.

**[idea]** Things that change the bits per value or their distribution, cheapest first: per-token or per-block scales
instead of per-channel; a few outlier channels per head kept at 8 bits while the rest go to 4; a delta along the token
axis for values (smoother than keys); a rotation or Hadamard transform to shrink outliers before quantising. A group
scale instead of a per-channel one saves metadata (§3), not bits: the width is what costs quality (§5).

## 3. Metadata is part of the size

**[here]** One float16 scale per (layer, 2, head, channel) with 256 tokens is 2 bytes per 256 values = 0.0625 bits per
value: 0.78% of an 8-bit code and 1.6% of a 4-bit code. Float32 scales would double that. Count it before you claim a
gain, and check whether your idea moves the scale count as well as the payload.

**[R]** Metadata is also the fragile part: in int8 KV at 5e-6, scale flips lost 555 of 900 items while code flips lost
5. A scale calibrated on WikiText saturated values in all 900 eval items — calibration text that differs from eval text
is a real failure mode, and here the six texts are all you have, so do not fit anything to one of them.

## 4. Lossless coding, and the reference in refs/kv/rans.py

`refs/kv/rans.py` is a numpy interleaved rANS: uint8 alphabet, 12-bit probabilities (M = 4096), 32-bit state kept in
[2^23, 256·2^23), byte renormalisation, arrays shaped `[unit, position, lane]`. It gives you two byte layouts for the
same coder:

- **shared** — one stream per unit, bytes in decoder read order. One flipped bit changes how many bytes a lane consumes,
  so every later read of every lane is misaligned: the damage runs to the end of the unit.
- **lane** — one stream per lane with lengths in the header, so a flip only disturbs its own lane.

Both decoders return `oob` (read past the end) and `final_ok` (every lane ends at the encoder's start state and the
stream is fully consumed) instead of raising: a free sanity check, and worth keeping in anything you ship.
**[R]** One flipped bit in a shared stream corrupted about half a chunk (15k to 260k values); one CRC32 per chunk costs
about 0.003% at int8 with 64-token chunks. Add a checksum on day one — it also catches your own bugs.
**[idea]** `encode`/`decode_*` take a per-position table id (`tid`), so per-position histograms are already expressible;
and `lzma`/`bz2` from the standard library are free to try before writing a coder.

## 5. Quality: what the score does not see

- **[here]** What a width costs here: the baseline codec with only its width changed (one fp16 scale per channel,
  values as int8 symbols, then zlib; dev, 6 texts, 594ea65):

  | bits | bits/value | score | mean dNLL | worst | valid |
  |---|---|---|---|---|---|
  | 8 | 7.540 | 2.1220 | +0.00070 | 0.008 | yes |
  | 4 | 3.635 | 4.40 | +0.01320 | 0.042 | no, mean limit 0.01 |
  | 3 | 2.435 | 6.57 | +0.17817 | 0.286 | no |
  | 2 | 1.010 | 15.85 | +3.96546 | 4.969 | no |

  The 4/3/2-bit rows are invalid, so their score column is only the ratio their size would give. So 2 bits is not
  "where the budget starts to bind": it is ~400× the mean limit, and 4 bits on every channel is already 1.3× over.
  **[R]**'s 2-bit KIVI at 0.028 is a much better 2-bit scheme than a per-channel scale and still 3× this limit. What can
  land is 8 bits, or 4 bits with the damage moved off the channels that carry attention — the 12/07 rehearsal landed
  5.80 that way (4 bits on most channels, 3 on the smallest, token 0 exact) at gate mean 0.00926.
- **[here]** dev and gate differ by about as much as the quality limit, so a try near the limit can fail at the gate.
  Across the five landings of the 12/07 rehearsal the dev→gate shift in the mean was −0.002, −0.002, −0.003, +0.008,
  +0.006 (σ ≈ 0.005 against a 0.01 limit), and one codec read 0.00216 on dev and 0.00926 on gate. Aim for half the limit
  on dev, and read the worst text too (`./x eval --items`).
- **[R]** Much of the first chunk's damage on Qwen came from token 0. **[idea]** Keep token 0 (or the first few tokens)
  exact and compress the rest; that costs one token out of 256.
- **[R]** Two models disagreed strongly on the same codec damage: do not tune a codec on one text or one model if the
  score covers more. Here it is one small model and six short texts, and `TASK.md` says what that is worth.
- **[R]** FP8 E4M3 has no Inf and overflows to NaN depending on the conversion; this evaluator treats any non-finite
  value or score as invalid, so fix the NaN policy before measuring anything.

## 6. Habits that keep a result real

- Steer with dNLL, decide with the score, and compare against the uncompressed model, not only against your own clean
  decode.
- The best of many tries is biased: log every try on the board, and let `land` re-score the winner on `gate`.
- Determinism: size is deterministic, so a size difference is real; a timing difference needs repeats.
- Never tune on `gate`, and never read `task/data/gate`.
