# Public contest recon: methods actually published by other participants

Date: 2026-12-11. Sources are public participant repositories. Board/P values below are **participant-reported official
metrics unless explicitly marked local**; they are not independently reproduced by us and are not our evidence.
Current top-five ownership/methods remain unknown. Do not attach any of these methods to a top-five team without a
public ownership link.

## Strongest new evidence

### 1. Same codec, radically different selector quality (public participant submission)

Repo: <https://github.com/sunporay/kv-cache-hackathon/tree/03034e934ae9e80d278f68883db26f26c146a25e>
Primary handoff: `submission/README_handoff_draft.md`.

| Method | Retained | Local | Participant-reported official |
|---|---:|---|---|
| SnapKV-like + INT4 | 50% | not run | **6.038x / P 29.89** |
| KVzap-Linear + INT4 | 25% | 11.320x / P 99.86 (100 selected RULER questions) | **P 99.85**; official CR not published |
| KVzip+ + INT4 | 50% | 6.009x / P 100.43 (same 100) | **P 100**; official CR not published |

All local arms share INT4, group 64, grouped K/V, fp32 scale/offset, and 16 sinks + 128 recent positions in bf16.
KVzap weights/assets are 4.52 MiB and fit the cap. Local P95 compression: KVzap 0.45–0.54 s, KVzip+ 16.25–16.36 s.
Only 50%/25% were run; 12.5%/6.25% were explicitly not tested.

**Direction:** eviction itself is not inherently broken. Tail-window SnapKV can fail catastrophically while learned or
reconstruction-based selection remains near perfect. Selector quality dominates before deleting every pruning idea.
The participant's local RULER100 numbers are public evidence about their validation, not the hidden judge.

### 2. Channel-mixed precision is a credible >100x direction, but local-only here

Repo/branch: <https://github.com/ilsao/EdgeAI-Hackathon/tree/f7b46337eca022e31822d5dee32d2bd340be1494>
Primary files: `bench/channel-results.md` and paired bench files.

All arms retain the same 5% positions per head. KIT uses K channels BF16/INT4/INT2 = 0/16/112, V INT2 and
DEFLATE. Results: **127.33x / P 95.02**, 10.60 s H200, no item over 60 s. MIX = **109.18x / P 95.90**. The matched
P50 control is 74.49x / P 94.60. KIT reduces serialized bytes 41.49% versus P50; its P delta is +0.43 with paired
95% interval [-1.87, +2.73], so quality improvement is **not resolved**. This is an exp development branch using
LongBench100 with their local protocol, explicitly not a validated official competition submission.

**Direction:** channel-wise mixed bits can be a larger lever than plain entropy tweaks. It deserves a small, separately
reviewed matched-byte/position/control experiment, without treating 127x as our expected result.

## Other confirmed public implementations

### team22: audit trail of a failed pruning submission and full-token alternatives
<https://github.com/asddzxcc1856/EdgeAI_team22/tree/cbde92753d39b7cc8bf35514b7a69e5fcd053007>

- Public README/report says SnapKV r40 + KIVI2 was **12.00x / P 22.67 official** (participant-reported), motivating a
  no-eviction direction. This independently resembles three other SnapKV failure reports, including ours.
- v1 is pure KIVI-2bit, full positions, no eviction.
- v2 is KVTC: de-RoPE -> per-layer PCA(rank 512) -> dynamic-programming bit allocation -> grouped quantization -> zlib.
  Its artifact contains 75,708,873 B = 72.20 MiB of general PCA bases/means/allocations. Local stand-in report:
  10.23x / P 102.5 (25 samples), **no official score**. The README itself says adapted/partial reimplementation, not
  official reproduction.
- Other branches have calibrated per-layer K/V bit search and additional reports; branch content varies, so cite exact
  commits rather than `main`.

### sgoina: full-length, anchored quantizer
<https://github.com/sgoina/KV-Cache-Compression/tree/4de50a74151636898082078de999feb15b06ae8f>

- K: de-RoPE, groups of 128 tokens, 3-bit mean/scale quantization, re-RoPE at original positions.
- V: signed Hadamard rotation plus 2-bit Lloyd-Max.
- Prefix 4 + recent 64 + 32 per-head high-attention anchors in BF16; decompression restores the original full length,
  runs no model, and needs no external asset.
- Participant reports 5.65x / P 99.44 official and 5.638x / P 100 on 9 local sequences.
- **Strong secondary ownership match:** the public `site/board.json` row for `杜絕Prompt Injection從你我做起` has
  **5.645825801388659x / P 99.4431375676255**, which rounds to precisely the repo's 5.65x / P 99.44. This is much
  stronger than a generic same-interface match and identifies that team as the likely owner. It is still secondary
  rather than a self-declared team link, and the team is outside the current top five.

### team22 background notes are not universal laws

The public record supports several negative results: SnapKV-family failures, Turbo/Polar low-bit collapse, and weak
local generalization. It does not prove all eviction, all 2-bit schemes, or all tail-window methods are invalid.
KVzap/KVzip+ above are direct counterexamples to "do not evict".

## Changes worth considering in our work

1. Add a **KVzap-Linear-style hidden-state scorer** candidate with the published small Linear weights, if their license
   and general-parameters constraint are independently checked. Reuse our position-safe padding/mask and time gates;
   do not assume the other participant's score transfers.
2. Start a separate **channel-mixed precision** card, with KIT/MIX as motivation only. Pre-register matched selector,
   positions, bytes and local P50-like control. Look at per-task loss and bootstrap interval, not just 127x.
3. Preserve the no-eviction K3/V2 controls. Runtime and metric mismatch remain unsettled; public methods do not identify
   the official dataset or whether questions are in prefill.
4. Do not react by blanket disabling eviction. Replace the current tail-window/top-k family only after a paired local
   comparison and an official-position-safe structural smoke.

These public methods are leads for experiments, not incumbent replacements and not official submissions. No external
issue/comment is posted to their repos.

## Follow-up 2026-12-11: score cliffs and structural leads

A second DeepSeek wave rechecked `sunporay/kv-cache-hackathon`: the same code family using KVzap-Linear gets **29.92x / P 99.87 at 20% keep** (a current-board matching score also exists), but **85.62 at 12.5% keep**, while local validation reports P 97.16.
Source: `submission/kvzap_v2_k20_k3/README.md`. The good .20 result is independently readable on the public board; .125 remains an author-reported official number. Treat this as a sparse-operating-point cliff, not proof that every .125 retainer must fail everywhere. It is one direct falsifier of 'just reduce keep further to hit 56–60x' and argues for structure-preserving representations instead.

The public xKV cross-layer group implementation at
<https://github.com/asddzxcc1856/EdgeAI_team22/blob/cbde92753d39b7cc8bf35514b7a69e5fcd053007/submissions/candidates/xkv_g4_r384_576_q8_z/compress.py>
groups 4 layers, performs per-prompt group SVD and uses low-bit factors + zlib. The decompress is matrix multiplication against stored factors only. It satisfies our tensor-only no-model decompression interface, but its own public result is only 9.70x / P 98.1 on a small local stand-in; there is no official top-k confirmation. Upstream xKV is Apache-2.0. Our pending probe (#38) is therefore about the 36-layer energy cliff and **basis bytes**, not reusing their implementation or promising 291x. The worker's math and 24 tests alone still contain no real Qwen3-8B K/V measurements and do not yet validate shared-vs-layerwise base accounting as an end-to-end answer.

The lab's AutoCache paper also motivates adding MRCR-style difflib-scored long responses to the otherwise RULER-like calibration mix, not claiming MRCR is the official dataset. Fit/pre-register with 265 and 283 and then check 112/123 without changing sample or metric. Independent one-change diagnostics are last-128 bits, 16 sinks and center=0 (plus the current v8g200/t128 arms). Original 339 measured 97.05 / 15.50x on the board; similar P alone cannot tell whether keep, bits or a codec/scoring/preprocessing difference is causal. Evaluate every change independently and timestamp predictions before checking scores.

For #37, `openai/mrcr` is pinned by revision and the first two length buckets, with deterministic needle variants and fixed seeds. At that earlier investigation stage, LongBench evaluation had been deferred; MRCR was subsequently run and shown not to reproduce the board. Use its later scores only as stress tests, not as a substitute official dataset.

## Verified public updates on 2026-12-11, 23:47 CST

Three short DeepSeek research jobs inspected public participant repositories and related primary sources; the following facts were then directly checked against the linked primary material. They are external authors' claims, not our new experimental measurements. None of these findings assigns ownership of the current 72.167976x / P 96.378177 public-board leader, whose method remains unknown.

* **team22's newer local operating point**: [reproduction_status.md at 29e35e2e02](https://github.com/asddzxcc1856/EdgeAI_team22/blob/29e35e2e02/literature/reproduction_status.md) explicitly labels the score as local/stand-in, not official. `kvtc_a0.5_w32` reports **44.75x / 100.0 on only 10 local 16K questions**. Its shorter-context entries have different CR/P, so this cannot establish either a 4K–16K certification or official P>=95. It is a useful operating-point lead, not earned 50x evidence.
* **ilsao's higher-rate branch**: [the branch results at 155eb38bc3](https://github.com/ilsao/EdgeAI-Hackathon/blob/155eb38bc3/bench/highrate/results/submissions.md) report `pq4_155` at **49.07x / 93.99% locally**, not passing a 95 bar, while `plus3_fast` reports 31.36x / 94.81%. Both are the author's local measurements, not official P. Wide confidence intervals and merged subsets do not make a single favourable sub-batch a general result.
* **OnlyTerp has a non-comparable ratio field**: at its current pinned file [pipeline_fast.py @79d290621166](https://github.com/OnlyTerp/kvtc/blob/79d290621166a9ebcace8b992c2c7ee996d48194/src/pipeline_fast.py), `total_original_bytes` sums only middle rows and `total_compressed_bytes` sums only entropy payload bytes. It still stores sinks, recent window, bit widths, scales, zero points and position metadata elsewhere. `benchmark_v4.py` then averages that metadata ratio. Therefore a K2/V4 cosine reference is meaningful where the appropriate reconstruction checks are stated, but **the reported 6–9x-style ratio cannot be compared with our complete torch.save CR**.
* **Original KVTC differs from OnlyTerp**: [Appendix B.17](https://arxiv.org/html/2511.01815v2#A2.SS17) explicitly enumerates `types = [None, int2, int4, fp8]` and `allowed_block_sizes = [1, 16, 64, 256, 1024]` for DP-selected contiguous component blocks, including the overhead of per-group shift and scale. The third-party per-coefficient 0–16-bit/greedy allocator is a different design. Paper B.4 also states the default equal K/V **compression ratios**, not a universal K3/V2 scalar bit allocation. Its large global projection is not interchangeable with our per-head 128-dim assets.
* **Ada-KV is a selector-allocation idea, not validated KVzap evidence**: [primary paper](https://arxiv.org/abs/2407.11550) pools attention-derived scores across heads and reallocates a fixed global budget rather than prescribing a fixed fraction per head. Its code licence API currently returns `NOASSERTION`, so take the principle, not copied unlicensed code. This could motivate a future equal-bytes/equal-total-kept-slots comparison only if #41's actual scores and shape/offset costs justify it. Published attention-score gains cannot be asserted to transfer to the KVzap-Linear hidden-state scorer. No job was dispatched for this suggestion.

**Follow-up:** team22's [submission diff `4cf3ea0aad69`](https://github.com/asddzxcc1856/EdgeAI_team22/commit/4cf3ea0aad69) now reports v4 `a0.5_w32` as **official 38.59x / P 83.12, failed**, replacing the local-only candidate interpretation. This directly demonstrates why the 10-question 16K local 44.75x/100.0 result could not be taken as an official 40x+ success. It does not falsify all KVTC/no-eviction variants and does not identify a new public rank-5 P 99.720837 / 37.236978x entry, whose method remains unconfirmed by a primary public explanation.

The compact worker deliverables and direct-check notes remain in local `runs/monitor/r{1,2,3}_report.md` and `kvtc_notes.md`; a report being short does not make it proof. No GPU/nano4 job, benchmark-site scan or submission was used in this recon wave.
