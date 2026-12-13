# KVPress question-agnostic presses: what is worth porting into v5

Source pinned at **github.com/NVIDIA/kvpress @ `0c91170`** (2026-12-07), cloned outside this repo; line numbers are that
commit. Our implementation is `kvhack/solutions/v5.py`. `[src]` = stated in the code, paper or leaderboard config;
`[inf]` = my inference, not measured here.

**Reference numbers.** Unless marked otherwise, all RULER numbers are the public KVpress leaderboard for **Qwen3-8B,
RULER-4K (13 tasks, 500 items each, string match, greedy), context-only compression, `query_aware: false`**, i.e. the
same protocol as our judge. Uncompressed = **95.32**. The directory label is the *evicted* fraction, so 0.88 keeps
12.5%. These runs store retained pairs in bf16, so they isolate *which* tokens to keep; our ratio additionally comes
from bits, and a P gain at fixed slots carries over directly.
Leaderboard: <https://huggingface.co/spaces/nvidia/kvpress-leaderboard> (configs in each `config.yaml`).

## A. Reconstruction-scored family (query-agnostic by construction)

All of these only *select* KV pairs; none needs the model in `decompress()`, and none needs a second model at decode.

| press | score (source) | extra forward/backward at 16k | extra peak memory at 16k `[inf]` | training / assets | RULER-4K Qwen3-8B |
|---|---|---|---|---|---|
| **KVzip** `kvpress/presses/kvzip_press.py` L321-363, L178-204 | `s_i = max_{j∈replay} max_{g∈GQA} softmax_j(q·k/√d)_i` (L356); replay = prefill cache + `n_sink` + chunk, chunk keys causal-masked (L287-309) | prefill + ⌈16384/2048⌉=8 passes of ~2.1k tokens ≈ 16.6k token-forwards; code warns "2–3× prefilling cost" (L62-66) `[src]` | 0.51 GB (32 q-heads × 2.1k q × 4.1k k, bf16), one layer at a time, ~1 GB peak while softmax copies it; cache itself 2.25 GB | none | **92.24** @0.875 evicted (95.18 @0.5, 95.02 @0.75, 58.82 @0.9375). Paper Fig. 17 (Qwen3-8B, avg RULER) holds near the uncompressed line at 0.25 cache ratio — figure only, no table: <https://arxiv.org/abs/2505.23416> |
| **KVzip+** same file, L343-353 | `s_i⁺ = max_j a_ji · ‖W_O v_i‖ / ‖h_j‖` (divide rows by the replay token's hidden-state norm, multiply columns by the projected value norm) | identical to KVzip (no extra pass) | +0.51 GB transient (two bf16 copies of the attention matrix) | none | **93.73** @0.875 (+1.49 vs KVzip), 95.20 @0.75, **75.97** @0.9375 (+17.2). Defined in the KVzap paper §3.2, which reports "KVzip+ consistently matches or exceeds KVzip" (figures only): <https://arxiv.org/abs/2601.07891> |
| **KVgrad** `kvpress/presses/kvgrad_press.py` L79-116, L166-185, L219-242 | `S = max_{p∈chunk} A_{p,c} · ‖v_c W_O‖ · ‖∂Φ/∂a_p‖`, `Φ = Σ_p ‖h_p^L‖²`, chunk 256 (L116) | prefill + 64×(forward+backward) of ~286 tokens ≈ 18k token-forwards + backward; code says "3–4× prefilling cost" (L124-129) `[src]` | ~19 MB scores + autograd graph for 36 layers × 286 tokens (≈0.1–0.4 GB) | none (gradients only) | **90.97** @0.875 (−1.27 vs KVzip), 95.03 @0.75, 78.42 @0.9375. No paper table found; leaderboard run. Paper: <https://openreview.net/forum?id=cg1wTCJjjk> |
| **EchoPress** `kvpress/presses/echo_press.py` L100-134, L136-175 | KVzip score, but the replay queries are the *prefill* queries re-rotated to the repetition positions with RoPE (L121-125), against the cached keys; chunk 1 is replayed exactly and maps later chunks' scores onto its per-(layer, KV-head) quantiles (L164-175) | prefill (+ virtual scores inside its hook) + **one** chunk pass: 1.7–19.6× less compression overhead than KVzip `[src]` | 1.0–1.5 GB during the hook (2048×4100×32, bf16 matmul then fp32 softmax) + one 0.51 GB chunk pass | none | **92.1** @0.875 (KVzip 92.2); within 0.21 pts of KVzip at r≤0.75, +0.24 at 0.9; RULER-32K/64K within 2.8 pts: <https://arxiv.org/abs/2610.00412> |
| **FastKVzip** `kvpress/presses/fastkvzip_press.py` L55-72, L83-143 | `s = mean_groups 1/(1 + Σ_{s∈sink} exp(logit_base_s − logit))` from a trained per-layer gate on hidden states (L55-72); sinks and a 2%-of-context tail forced to 1.0 (L252-261) | prefill only (no extra pass); 5× faster prefill than KVzip at 170k `[src]` | 180.6 MiB weights resident + 19 MB scores | **trained gates**, `Jang-Hyun/Fast-KVzip/qwen3-8b/q4_dim16_sink16.pt` = 189,317,516 B = **180.6 MiB > our 100 MiB cap** | **88.78** @0.875 (−3.46), 94.78 @0.75, 95.23 @0.5. No RULER in the paper (SCBench/MRCR/AIME/MATH only): <https://arxiv.org/abs/2601.17668> |
| **KVzap** `kvpress/presses/kvzap_press.py` L54-83 | linear or MLP surrogate of `log s⁺` on hidden states, thresholded (not top-k), + 128-token sliding window | prefill only; ≤1.1% extra compute `[src]` | 4.7 MB (linear) / 289 MiB (MLP) weights | trained surrogate: linear 4,725,592 B (fits), MLP 302,667,192 B (**> cap**) | linear τ=−5: **95.31** but at a threshold-determined ratio, not a fixed one (the paper reports 2.7–3.5× average over its settings), so not comparable at our ratio; MLP τ=−4: 95.09 |
| **RestoreKV / RestoreKV+** `kvpress/presses/restorekv_press.py` L19-29, L69-102 | KVzip(+) scoring, plus 8 learned restore tokens that attend to the full cache in one LoRA-adapted pass and occupy 8×L×H slots of the same budget | KVzip passes + one 8-token pass (<0.5% overhead `[src]`) | KVzip + negligible | **trained** PEFT LoRA + embeddings: `higokri/RestoreKV-Qwen3-8B` 43,713,952 B = **41.7 MiB (fits)** | RestoreKV **94.24**, RestoreKV+ **94.61** @0.875 (best of all); paper: 5% budget 38.2→73.2 on Qwen3-4B, 86.4 at 16× on the KVpress benchmark: <https://arxiv.org/abs/2608.01247> |

## B. Other question-agnostic presses (no replay; cheap, but weaker)

Scores come from the prefill pass only, so they are "free" and are useful controls. They share the same storage
interface: they only choose which pairs to keep, so `decompress()` needs no model either. RULER-4K Qwen3-8B average,
evicted 0.50 / 0.75 / 0.875 (uncompressed 95.32):

| press | score | 0.50 | 0.75 | 0.875 |
|---|---|---|---|---|
| Compactor + AdaKV `compactor_press.py` L87-122 (blend of `non_causal_attention_press.py` L18-120 and `leverage_press.py` L61-110) | z-normalised non-causal chunked attention (chunk 256) blended with approximate leverage on pre-RoPE keys | 92.35 | 76.47 | 55.06 |
| LagKV `lagkv_press.py` L45-97 | per-128-block lag-relative spread of K and V, ranked within the block | 82.51 | 65.49 | 46.52 |
| KeyDiff `keydiff_press.py` L36-42 | −cosine(key, mean key of the head) | 78.57 | 64.44 | 45.51 |
| CUR `cur_press.py` L34-67 | (Σk²)(Σv²) leverage, local-window normalised | 75.69 | 40.36 | 15.61 |
| Knorm `knorm_press.py` L32-42 | −‖k‖ (float32 so ties do not decide the top-k) | 68.31 | 32.63 | 8.90 |
| StreamingLLM `streaming_llm_press.py` L38-54 | sinks + recent window | 61.13 | 42.44 | 26.99 |
| Random `random_press.py` | uniform | 50.83 | 12.43 | 4.23 |

Reading: below ~0.75 eviction every method is within noise of the full cache; the separation only appears at 0.875,
where the reconstruction family keeps 88–95 while every heuristic collapses. At 0.875 eviction KVzip keeps 96.8% of the
uncompressed score and KVzip+ 98.3%; both clear our P≥95 gate, but quantisation spends P on bits as well, so that
margin is the budget we want. Our contest lives in this regime once we push eviction past 80%, so only section A is
worth porting.

## C. `v5.recon_scores` (L241-292) vs KVPress KVzip

| item | v5 | KVzip | impact |
|---|---|---|---|
| chunk length | 2048 (`KVH_CHUNK`) | 2048 (L55) | none |
| repeat prompt | one fixed prompt for every chunk: `"\n\nRepeat the previous context exactly.<|im_end|>\n<|im_start|>assistant\n…"` (L237) | chunk 1 the same; chunk i>0 adds `"…starting with" + last 8 tokens of chunk i−1 + ":"` (L231, L259) | **medium**: the paper's Appendix C.2 says wording barely matters `[src]`, but the 8-token anchor is what tells the model *where to resume*; untested for our prompt `[inf]` |
| normalisation | none | optional KVzip+ `a·‖W_O v‖/‖h‖` (L343-353) | **high**: +1.5 pts at 0.875 eviction, +17 at 0.9375 `[src]` |
| max or mean | max over queries, then max over the 4 GQA heads (L273-276) | `amax` over (GQA group, query) (L356) | none (identical) |
| softmax denominator | full 16k cache + causal chunk keys, exact, via the flash-attention row LSE (L154-165, L269) | only `sink + scored chunk + repeated chunk` (L304), a memory approximation | **medium** `[inf]`: kvpress scores are renormalised over a subset, so published KVzip configs do not transfer to our exact denominator; our ranking is the more faithful one |
| layer/head budget | one budget per layer (`SCOPE=layer`), heads share it, ranks over H×n slots (L305-315) | one global top-k over all (layer, head) pairs, per-layer counts from `bincount` (L365-401); leaderboard runs `layerwise=False` | **high** `[inf]`: allows layer-adaptive and head-adaptive budgets; we force every layer to the same fraction |
| sink / tail | 4 sinks **and** last 16 tokens forced to inf (L301-302) | 4 sinks only (L53) | low; v5 is the safer one |
| precision | bf16 `baddbmm` of `−lse` against bf16 keys (L273) | bf16 matmul, bf16 softmax | low |
| chat prefix | assumes exactly 3 leading tokens (`<|im_start|>user\n`) before the context (L248) | derives prefix/suffix from the tokenizer chat template (L103-121) | low for quality, but brittle if the judge's template changes |

Three differences most likely to cost us quality: **no KVzip+ normalisation**, **uniform per-layer budget instead of a
global top-k**, and **no 8-token resume anchor in the repeat prompt**.

## D. What I would port, in order

1. **KVzip+ normalisation** into `recon_scores` (≈10 lines: `1/‖h_j‖` on the query axis, `‖W_O v_i‖` on the key axis,
   both already materialised in the replay pass). Evidence: +1.49 pts at 0.875 eviction and +17.2 at 0.9375 on
   Qwen3-8B RULER-4K `[src]`, zero extra forward passes, +0.5 GB transient `[inf]`. It is also exactly the factor our
   own distortion model wants: `‖W_O v_i‖` is the per-token `c_i`, `1/‖h_j‖` removes query-magnitude bias from the max.
   Test on the 78-item agnostic dev split at the current tiers, then at 12.5% retained.
2. **RestoreKV+ adapter** (41.7 MiB LoRA + 8 restore tokens, budget-matched). Evidence: 94.61 at 0.875 eviction, the
   best published number at our operating point (+0.88 over KVzip+, +2.4 over KVzip), and the paper's gains grow as the
   budget tightens (5% budget: 38.2→73.2 on Qwen3-4B), which is where our cwe/vt losses live. It fits the 100 MiB
   asset cap, adds no model at decompress (the restore K/V are stored like any other pair), and costs one 8-token pass.
   Blocker to clear with a person first: it needs `peft` at compress time, i.e. a new dependency.

Held in reserve: **EchoPress**. It is a pure cost reduction (7 of 8 chunk passes replaced by re-rotated prefill queries
plus a first-chunk quantile map) with quality 0.21 pts below KVzip at r≤0.75 `[src]`. Our measured compress time
(`notes/log.md`) still fits the per-item limit, so it buys no points today; it is the right move if 16k scoring ever
becomes the binding constraint, and it needs no assets.

Do not port: **KVgrad** (needs a backward per chunk, and 1.27 pts *worse* than plain KVzip at 0.875), **FastKVzip**
(180.6 MiB gate exceeds the cap, and 3.46 pts worse at 0.875), **KVzap-MLP** (289 MiB, over the cap), **KVzap-linear**
(cheap and fits, but it is a surrogate for KVzip+ — porting the normalisation directly is strictly better), and every
press in section B (37–83 pts worse at 0.875 eviction).

## E. Not verified here

- No RULER number is published for FastKVzip; KVgrad and RestoreKV have leaderboard runs but I found no paper table.
- All memory figures are my arithmetic for 36 layers, 32 query heads, 8 KV heads, head_dim 128, 16,384 tokens
  (bf16 cache = 2.25 GB), not measurements.
- Whether the KVzip+ gain survives at 20% retained *and* 3/2-bit quantisation is untested; the leaderboard numbers are
  eviction-only, bf16.
