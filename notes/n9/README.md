# N9 — zero-bit output-targeted re-rounding: falsified

`radical-P5` follow-up, 2026-12-12. Worktree `~/compress-loop-worktrees/ds-latent`
(branch `research/ds-latent`). CPU + one local RTX 3060, **0 SU**. Report: `reports/n9_falsify.json`.

## Verdict

**DEAD.** The mechanism works in its own metric and does not move the thing decode measures.

| what | 16k context, keep 0.12, step 2.1 |
|---|---|
| `gap_before` (full cache vs codec, next-token argmax) | **65.0 %** of 512 positions |
| `gap_after` (+/-1 repair) | 65.2 % |
| `recovery` | **-0.3 %** (the line was 50 %) |
| **control**: `gap_nodrop_before` (keep 1.0, same step, nothing dropped) | **4.3 %** |
| `ceiling_from_drops` = nodrop / before | **6.6 %** |

The control is the decisive number. At keep 0.12 the archive loses 88 % of the slots, and dropping them costs
65 % argmax agreement while kept-row rounding costs 4.3 %. **93 % of the damage is dropped rows**, which N9
by construction cannot touch; the best possible recovery is 6.6 %, 7.5x below the kill line. The repair also
makes the drop-free arm worse (4.3 % → 5.6 %), so the weights-only W is not even aligned with the model's
argmax sensitivity.

That the repair is implemented as specified, and not a strawman:

| | before | after repair |
|---|---|---|
| moved symbols | – | 6.4 % (P5's CPU figure: 0.89 % on 8k rows) |
| `e^T M e` (the repair's own objective, normalised) | 2.080 | 2.023 (−2.8 %) |
| reconstruction MSE, relative | 0.229 | 0.250 (+9 %) |

Lower in the decode-direction metric, higher in MSE — exactly the trade P5 reported, and it buys nothing at
the argmax. The gap is a ratio of two nearly identical counts (333/512 vs 334/512), so this is not noise
pointing the wrong way; it is a null.

## Method (why it is the right falsification)

Teacher forcing, no generation. Per item: one exact 16k prefill captures every layer's post-RoPE K/V and the
KVzap scores (v10's own `observe_prefill` arithmetic, bf16 matmul). Then the codec's **lossy part only**:
v10's selection at keep 0.12, de-RoPE, per-head mean and RMS, the fixed per-head KLT from `klt_v1.pt`,
round at step 2.1 (tail 0.5). The rANS coder is not run — it is lossless and N9 does not touch it, so a byte
round trip would only add time.

Four query windows per item (32 tokens at 0.35/0.55/0.75/0.95 of the context) are run through the 36 layers
twice: with the exact full cache restricted to positions ≤ each query (reference), and with the decoded
cache, same restriction (arm). Only the codec's own outputs differ, so the argmax comparison is
teacher-forced and position-resolved rather than a generation score.

Repair: each coded symbol picks `floor` or `ceil` of `y/step`, whichever lowers `e^T M e` with
`M = B^T W^T W B`. `W` comes from the model's weights, never from MSE: for a key it is the `q_proj` rows of
the four query heads that kv head feeds (`||W dk||` bounds the change of any attention logit against a
unit-norm hidden state); for a value it is those heads' `o_proj` columns summed. Coordinate descent uses the
exact quadratic — at a 6 % move rate the cross terms between symbols flipped together are not negligible and
a diagonal-only step *raises* the objective (measured: it did, 1.450 → 1.565 on a smoke run).

Model `Qwen/Qwen3-8B@b968826d`, RULER 16384 `--skip 4 --per-task 2`, tasks `niah_single_1`, `niah_single_2`,
4 items. Weights are streamed from the safetensors shards one layer at a time, so the 16.4 GB model runs on a
12 GB card; a 16k prefill takes 20 s and one arm 0.8 s.

## Cost, and what it would have cost on GPU

The repair adds **0.95 s** to a 16k item (compress arm 0.81 s → 1.72 s), far under the 15 s gate that the
current 24.5 s compress already misses. Nothing here needed a cluster GPU: the whole falsification is 0 SU.

## What would have made N9 alive

Only dropping fewer rows. The measurement says the knob that matters is `keep`, and the honest version of
this idea is "spend the kept-row budget better", not "re-round what is kept" — which is the opposite of
zero-bit, and a different try.

## Caveats

- 128 positions per item (512 total). Enough to separate 65 % from anything near 50 %; not a P table.
- No oracle-query repair arm: W is the compress-side-visible map only, which is all the mechanism can use.
- `reports/radical_P5.json` (the CPU direction-error measurement this followed) is not in this worktree, so
  the operating point was reproduced from the numbers quoted in the brief (keep 0.12, step 2.1, v10
  coordinates) rather than re-run.

Run: `TMPDIR=$HOME/tmp python notes/n9/n9_falsify.py --items 4 --win 32 --windows 0.35,0.55,0.75,0.95 --out <json>`
(needs `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; the reference pass over 16k keys is the memory peak).
