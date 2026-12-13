# KV cache compression hackathon — research log

## Phase 0 — problem

Contest (TA site, 2026-12-11 00:00 to 12-13 23:59): Qwen3-8B, prompts 4k–16k tokens. We submit `compress.py`
(class `KVCompressor`) and optionally `assets.pt`.

- Score: ratio R = Σ bf16 KV bytes / Σ `torch.save` bytes, rounded to 2 decimals.
- A result only ranks if performance P = 100 · Σ score / Σ score_uncompressed is at least 95.
- Ties on R are broken by P.
- On the hidden set, P < 60 is penalised.
- Limits: 3 submissions per 8 h window; 60 s per item on an RTX 5090 32 GB.
- decompress() may not run the model.

Decision: which compressor to submit in each window. Contribution category: engineering of a known method family,
with one principled piece (bit allocation from a distortion model). This is not a paper claim.

Dev data: `simonjegou/ruler` at 4096/8192/16384 (13 tasks × 500). It is used only to tune hyper-parameters; nothing
from it goes into `assets.pt` (contest rule 5).
- dev = per-task slots 0..k−1 of a seeded shuffle;
- test = slots from 100 on, never used for tuning, only to confirm a candidate before it is submitted.

## Phase 1 — model

Attention output for a future decode query q is o = Σ_t a_t v_t, with a_t = softmax_t(q·k_t/√d). The errors from
each kind of change are:

- Evicting t: o' − o ≈ a_t (o − v_t) / (1 − a_t). The error is proportional to a_t.
- Key error Δk_t: δℓ_t = q·Δk_t/√d, and o' − o ≈ Σ_t a_t (δℓ_t − Σ_s a_s δℓ_s) v_t. Again the error is
  proportional to a_t.
- Value error Δv_t: o' − o = a_t Δv_t.

So the expected squared error of token t at b_t bits is D_t(b_t) ≈ a_t² c_t 2^{−2 b_t}, where c_t depends on the
value spread and the key/value ranges. Eviction is the b_t = 0 end of the same curve, with D_t(0) ≈ a_t² c_t'.

Problem: minimise Σ_t D_t(b_t) subject to Σ_t b_t ≤ B.  (1)

Reverse water-filling (high-rate approximation) gives

    b_t = max(0, log2 a_t + ½ log2(c_t/θ)).  (2)

So a token gets one more bit for each doubling of its attention weight, and tokens below a threshold get no bits,
i.e. they are evicted. Uniform-bit eviction (SnapKV + fixed b) is the special case of a single tier.

Assumptions and limits:
- a_t is estimated from the last W prompt queries (the question), not from the real decode queries.
- The high-rate formula is poor at 1–2 bits.
- c_t is assumed roughly equal across tokens within a head.

### Predictions (written before any run)

- P1 (quantisation headroom): with no eviction, 4-bit (K per-channel over 128-token groups, V per-token) gives
  P ≥ 98 on dev.
- P2 (allocation): at a matched ratio R ≈ 20, a two-tier allocation from (2) beats the best uniform
  (KEEP, BITS) pair. The tiers are top tokens at b+2 bits, then b bits, then evicted. It must win by ≥ 2 points of P
  wherever the uniform P < 98.
  - Null: uniform is as good.
  - P2 is tested only where uniform P < 98, because otherwise there is no room to show a gain.

## Phase 4 — small-scale runs (dev = per-task 2 → 78 items; baseline score sum 72.37, one item ≈ 1.4 points of P)

Harness fixes before any number counted:
- One node had its GPU stuck in "HW Power Brake Slowdown" (345 MHz). `hold.sh` now refuses such a GPU.
- cuDNN SDPA recompiles (nvrtc) for every new key length, so it is disabled in the harness.
- Baseline rerun with the final harness (base_dev.jsonl).

| run | ratio | P | notes |
|---|---|---|---|
| v1 all tokens, 4-bit uniform (Hadamard, per-token) | 3.76 | 98.5 (78) | P1 holds: 4-bit is near lossless |
| v1 all tokens, 2-bit uniform | 7.11 | 57.6 (78) | uniform min/max 2-bit is unusable |
| v2 all tokens, 2-bit Lloyd-Max + mean removal | 7.52 | 95.4 (55) | +38 points over uniform at the same bits |
| v0 keep 20 %, 4-bit, pool 7 | 18.3 | 79.8 (52) | niah_single_3 (uuid) 0 % |
| v2 keep 20 %, 4-bit, pool 7 | 19.3 | 80.6 (29) | same failure |
| v2 keep 20 %, 4-bit, pool 31 | 19.3 | 97.7 (28) | span hypothesis: the answer is copied from tokens after the matched key |
| v2 keep 20 %, 4-bit, pool 7 + forward 32 | 19.3 | 96.4 (22) | same idea, forward only |

Finding: eviction failures were dominated by keeping too narrow a span around the matched key. The window queries
score the key phrase, but generation copies the value tokens that follow it (uuids are ~25 tokens).

### Matched-byte comparisons at ~20× (pool 31, layer scope, dev 78 unless noted)

| tiers | ratio | P | lost |
|---|---|---|---|
| 20 % × 4-bit | 19.34 | 96.55 | cwe 74, vt 83 |
| 10 % × 4 + 20 % × 2 | 19.04 | 97.24 | cwe 79, vt 87 |
| 5 % × 4 + 25 % × 2 | 21.61 | 96.55 | cwe 74, vt 83 |
| 25 % × 3 | 20.42 | 94.75 | qa_2 one item, cwe, vt |
| 37 % × 2 | 20.29 | 90.70 | niah_multikey_3 50 |
| 30 % × K3/V2 | 20.25 | 97.65 | cwe 81, qa_1 83, vt 90 |
| 20 % × 4, global scope | 19.34 | 94.24 | worse than layer scope; global scope dropped |
| 25 % × 2 | 29.98 | 88.97 | multikey_3, vt 57 |
| 15 % × 4 | 25.76 | 93.16 | |
| 10 % × 4 | 38.56 | 83.79 | |

Readings:
- Keys need ≥ 3 bits. niah_multikey_3 uses near-identical uuid keys, and 2-bit keys mix them up.
- Values tolerate 2 bits.
- P2 (two-tier beats uniform by ≥ 2 points) is not shown: the gains are +0.7, within noise (one item ≈ 1.4 points).
- The remaining losses are cwe and vt. Failure reading:
  - vt: chains are cut after 2–3 hops, because later links are barely attended by the question.
  - cwe: the frequency ranking is perturbed.
- Next (v3): score with the real decode queries. compress() greedy-decodes with the full cache (allowed by the
  rules) and uses the generated tokens' queries; these are the a_t of the distortion model.
- v4 adds zlib Huffman coding of the packed symbols.
  - Pitfall: torch.save (pickle protocol 2) stores Python `bytes` as a latin-1 string, which inflates it by ~1.5×,
    so the codes are stored as uint8 tensors.

### v3/v4: score with the real decode queries (lookahead)

Argument. Ada-KV's bound gives, for one decode step, ‖o' − o‖₁ ≤ 2 m_evicted · max‖v‖, where m_evicted is the
attention mass that step puts on evicted tokens.
- compress() decodes greedily with the full cache. If the evicted mass of every step on that trajectory is small
  compared with the logit margins, the compressed cache reproduces the same tokens.
- On that trajectory the window queries are only a proxy, while the generated queries are the exact a_t of the
  distortion model.
- This argues for scoring with the generated queries; it is not a proof, since the margins are not controlled.

| config (pool 31, K3/V2, layer scope) | ratio | dev P (78) | dev2 P (78) |
|---|---|---|---|
| v2 keep 30 % (no lookahead) | 20.25 | 97.65 | |
| v3 keep 30 %, lookahead 64 | 20.25 | 99.45 | |
| v2 keep 20 % (no lookahead) | 30.34 | 95.44 | |
| v3 keep 20 %, lookahead 64 | 30.34 | 98.20 | |
| v4 keep 20 % + zlib | 31.82 | (= v3) | 99.32 |
| v4 keep 15 % | 42.35 | 97.97 | |
| v4 keep 10 % | 63.29 | 97.51 | pending |

- zlib (Huffman-only, symbols packed per byte, sign plane split for 3-bit) adds +4.6 % ratio and is lossless.
- An 8-bit log-RMS scale adds +2.4 % on synthetic data; it is not yet run on dev.

## Calibration failure: the judge compresses the context before the question is seen

Submission 112 (v2 keep 20 % 4-bit, harness dev P 96.55) scored **P 24.97** on the leaderboard (30 items, ratio 19.34,
kept 20 %, compress + decompress 0.122 s per item). Checks on 13 dev items at 4k:

| harness variant | sub1 P |
|---|---|
| question inside the prompt (old harness) | 92 (11.9 / 13 items) |
| per-head mask ignored | 92: the mask is not the cause |
| mask inverted | 0 |
| mask tiled over query heads instead of grouped | 78 |
| question-agnostic (kvpress pipeline: only chat prefix + context is prefilled and compressed; question, template tail and answer prefix go through the compressed cache) | **51** |

Reading:
- `info` carries `context_length` and the data is kvpress's RULER, so the judge follows the kvpress pipeline.
- The last-W queries are then the end of the haystack, not the question.
- Any scoring from those queries (SnapKV, and the v3/v4 lookahead) cannot know which needle will be asked.
- From now on every number uses `KVH_AGNOSTIC=1`. Agnostic baselines: dev 72.37, dev2 74.10 (78 items each).

### v5: question-agnostic scoring by context reconstruction (KVzip idea)

compress() teacher-forces "Repeat the previous context exactly." followed by the context itself, in 2k-token chunks,
over the full cache. Every cache key t gets s_t = max over reconstruction queries and grouped heads of softmax(q·k/√d)_t.
- A token the model must read to reproduce the context gets a high score, whatever question comes later.
- Speed: the row log-sum-exp comes from the flash-attention kernel; the max pass is a bf16 baddbmm + amax.
- At 16k on H200: compress 5.4 s, of which reconstruction forward 2.1 s.
- RTX 5090 estimate (×4): about 22 s, inside the 60 s per-item limit together with prefill and decode.

## The no-eviction low-rank base at 300x: dead, and the residual budget is why

Both >=100x public implementations keep every position (ilsao's shared 256-dim sketch plus a global residual
budget, sgoina's spans), so the "stop deleting positions, make each one cheap" axis was the remaining route to
300x. Measured on CPU only, 0 SU, 19 min: at 491 B/token the best no-eviction low-rank codec leaves **0.2315**
relative residual, and E1 measured **P 32.37 at 0.2889** in these same coordinates. The residual budget, which is
the whole idea, buys 0.007 for 45 B/token because the residual is neither sparse over positions (top 10% = 0.16-
0.18 against 0.10 uniform) nor low-rank (a shared rank-256 basis keeps 0.0557 of it). Every byte in this family
is worth ~1e-4 of residual, so P >= 80 costs ~2400 B/token, i.e. **62x, not 300x**. Details and the reproduced
E1 anchors (0.1949 vs 0.1948, 0.2892 vs 0.2889) in `lowrank.md` and `reports/lowrank.json`.
