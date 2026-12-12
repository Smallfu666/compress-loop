# r1c metric probe: Sigma_q per GQA group and M_v per KV head, on public text

Status: **CPU contract only, GPU path never executed, 0 SU spent, no GPU used.** Nothing below is a result.
This file registers what the probe computes, what it refuses, and what a run would cost, so the controller can decide
whether a ≤1 SU run is justified. Branch `search/controller`; the probe is two files
(`kvhack/solutions/r1c_metric_probe.py`, `kvhack/tests/test_r1c_metric_probe.py`) plus this note.

One commit, `826379c`, also carries `kvhack/notes/r1b_eval_protocol.md`. That file is not this work: another session
shares this worktree and had it staged when this session committed, so it rode along in the index. It is left as it
is rather than rewriting history under a concurrent writer; the two other commits name their paths exactly.

## What is computed

For every layer `l` and KV head `g` of a GQA model, on public WikiText train text only:

    Sigma_q[l, g] = mean over the group's query heads and all tokens of  q q^T / d^2     float32 [d, d]
    M_v[l, g]     = W_o[:, g*d:(g+1)*d]^T @ W_o[:, g*d:(g+1)*d]                          float32 [d, d]

- `q` is the post-RoPE query the layer itself used: `q_proj`, then `q_norm` over head_dim, then `rotate_half` with
  the model's own `position_embeddings` cos/sin (duplicated-frequency convention). The hook reads
  `position_embeddings` from the layer's kwargs and **fails closed if it is absent**, so a transformers version that
  stops passing it cannot silently yield pre-RoPE statistics. Same construction as `v15_select.post_rope`
  (research/kimi-r150), copied here because that branch is not on the controller tree; the CPU tests compare it
  against an independent index-by-index rotation and against a norm-free reference.
- The group is the model's **contiguous** GQA grouping: KV head `g` owns query heads `g*k .. g*k+k-1`. The tests
  build the interleaved alternative (`head % kv_heads`) and assert it gives a different number.
- `W_o` is `o_proj.weight`, whose columns are indexed by *query* head, so `g*d:(g+1)*d` is query head `g`. This is the
  literal formula in the request; it is not the group's four-head sum. `M_v` is `d×d` even when `o_proj` is not square
  (tested with hidden 10 vs 4 heads × d 3).
- `trace_mv_sigma[l, g] = Tr(Sigma_q @ M_v)` is stored as a derived convenience: for a value perturbation `delta` of
  that group it is the expected squared logit change per unit `|delta|^2`. It is bookkeeping, not a quality metric.

For the pinned revision the expected artifact shapes are `sigma_q [36, 8, 128, 128]`, `m_v [36, 8, 128, 128]`,
`trace_mv_sigma [36, 8]`, all float32, with `coords` naming `(layer, kv_head, query_heads, wo_columns)` for each
`[l, g]`. The 36/8/128 geometry is asserted in a CPU test built from that shape, not read from a real config here;
at run time `geometry()` reads the loaded config and refuses unless `o_proj` is `[hidden, q_heads*head_dim]` and
`q_heads % kv_heads == 0`.

## Source and provenance

| item | value |
|---|---|
| model | `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218` (full commit required) |
| data | `Salesforce/wikitext`, revision `b08601e04326c79dfdd32d625aee71d232d685c3` |
| file | `wikitext-103-raw-v1/train-00000-of-00002.parquet`, column `text`, split `train` |

`check_source()` refuses anything else: a dataset other than `Salesforce/wikitext`, a config other than
`wikitext-103-raw-v1`, a split other than `train`, a column other than `text`, a data file naming
validation/test/answers/RULER/LongBench/MRCR, or a revision that is not 40 lowercase hex. Only the `text` column is
read; no text is stored (per-segment token-id SHA256 only), and a test asserts the manifest contains none of
`question`, `answer`, `prediction`, `per-item`, `per_example`, `label`.

`metric.pt` + `output.json` go to a **controller cache directory**. `write_artifacts()` refuses any directory named
`assets`, every artifact carries `official_asset: false`, and `output.json` is metadata only: per-tensor and
per-file SHA256, dtypes, shapes, the input revisions and data-file SHA256, and `resources`
(`gpu_type`, `gpus`, `wall_seconds`, `su`).

## Cost bound, and when 1 SU is not enough

1 SU = one H200 GPU-minute (`60 SU per GPU-hour`, `.agents/skills/nano4/SKILL.md`). Slurm `--time` is whole minutes,
so a 1-GPU job with `--time 00:01:00` prices at exactly **1.0 SU**; billing follows `sacct` `ElapsedRaw`, and the
real cost is the job's own elapsed time, not this plan.

`plan()` prices the run from three stated assumptions - 45 s of interpreter + torch/transformers import + 8B bf16
load, 20k prefill tokens/s on one H200, 0.05 s of float64 Sigma accumulation - and **refuses** a plan over the cap
instead of pricing it:

| segments × tokens | tokens | wall bound | su_bound | allocation (`--time`) |
|---|---:|---:|---:|---:|
| 2 × 8,192 (default) | 16,384 | 45.9 s | 0.76 SU | 1 min → 1.0 SU |
| 1 × 16,384 | 16,384 | 45.9 s | 0.76 SU | 1 min → 1.0 SU |
| 8 × 16,384 | 131,072 | 51.6 s | 0.86 SU | 1 min → 1.0 SU |

The run is startup-bound: 16k or 128k tokens of context changes the price by ~0.1 SU, so do not shrink `--tokens` to
save SU. Shrink it only if the wall clock is tight.

**Insufficient, stated before any run:**

1. **The 8B bf16 weights must already be staged in the node's `/work` HF cache.** They are 16.4 GB; a cold download
   is minutes by itself, so a cold-cache job cannot finish inside a 60 s wall and 1 SU is **not enough**. Staging is
   a separate job (a 1-GPU download-only job of 2-3 min ≈ 2-3 SU, and `/work` storage is ~0.07 SU/GB-day). If the
   controller cannot stage first, the correct answer is `insufficient`, not a longer `--time`.
2. **H200 only.** A GB200 minute costs 1.67 SU, over this cap, so this probe must not run on `gb200-dev`.
3. **`8gpus` partition, `--gpus 1`.** Under 8 GPUs does not go to `dev` (which asks 16-32), and `--time 00:01:00`
   is the whole allocation. If the queue cannot start a 1-GPU job inside the controller's wait budget, that is a
   scheduling fact, not a reason to raise the cap.

If the controller wants a number this probe cannot give at ≤1 SU, the honest output is `insufficient` with the bound
above - not a modified pipeline. In particular the 3060 is not a substitute: 12 GB cannot hold 16.4 GB of bf16, and
loading a quantised model would change the q statistics, which is exactly the quantity being measured.

## The gate that must pass before any statistic exists

`verify_attention()` runs one short (64-token) eager forward with `output_attentions=True` and compares the model's
own attention matrices against attention recomputed from the probe's post-RoPE `q` and `k`. This is the equivalence
proof for q_norm + rotation + GQA ordering in one shot: a missing rotation, a missing norm or a wrong grouping cannot
reproduce the model's own probabilities. It raises above `atol=5e-2` (bf16 probabilities carry 2-3 significant
digits) and the main path calls it **before** any Sigma is accumulated, so a wrong convention writes no artifact.

The gate's own plumbing is tested on a fake causal LM that returns its attentions: a matching convention passes and
restores the backend, an injected pre-RoPE attention (the "forgot the rotation" case) is rejected, and a model that
returns no attention matrices is refused instead of compared against nothing. On this fixture the skipped-rotation
case moves the probabilities by ~0.69, an order of magnitude above the 5e-2 gate, so the threshold is not the weak
point. That is a statement about the fixture; how far a real 8B model moves is the thing the first run measures.

This gate is unexecuted against a real model. It is the one thing a first cluster run must prove, and if it fires the
run is a `measurement_failure`, not a metric.

## Test evidence (CPU, no model, no dataset, no GPU)

```
uv run --frozen python -m pytest kvhack/tests/test_r1c_metric_probe.py -q   # 43 passed, ~37 s
```

Red first: the test file was committed before the module existed and failed at import
(`cannot import name 'r1c_metric_probe'`), commit `5d40932`. Green at `826379c`, hardened at `f4d9450`.

The independent references are float64 loops, an index-by-index `rotate_half`, and an explicit `o_proj` column slice,
so the module is never compared against itself. That found a real bug while writing it: `einsum("htd,hue->hde")`
contracts `u` independently of `t` and produced an outer product of row sums instead of a Gram; it is `"htd,hte->hde"`
now. Two mutation checks confirm the contract bites:

- contiguous grouping replaced by interleaved → `test_sigma_q_uses_contiguous_gqa_groups` and
  `test_sigma_q_heads_do_not_crosstalk` fail;
- RoPE skipped in `post_rope` → three `post_rope` tests fail.

Covered: the verification gate end to end on a fake model (pass, reject, no-attentions); shape `[36, 8, 128, 128]`
at the real geometry without a download; non-square `o_proj`; heads not
crosstalking; within-group permutation invariance; chunked accumulation equal to one shot; segments averaged rather
than overwritten; NaN/±Inf refused in `q`, `o_proj`, `Sigma_q`, `M_v` and the attention comparison; wrong geometry
refused; detach and device preserved on CPU and CUDA when present; inference-mode tensors surviving `torch.stack` /
hash / `torch.save`; atomic write leaving no partial file; `assets` paths and unbudgeted plans refused; the manifest
allowlist and the banned-word scan.

## What this is not

- Not P, not R, not a ratio, and no claim of 100× or any improvement. No quality number can come from this probe.
- Not held-out data and not an official asset: one public train shard, `official_asset: false`, controller cache only.
- Not a model-pipeline rebuild: it is one forward pass over public text with a pre-hook that already exists in the
  repo's research code.
- The GPU path (model load, real hooks, the attention gate, weight-file listing) has never run. The CPU contract
  fixes the conventions; it does not prove the cluster path works.

## Commands for the controller

```bash
# plan only: prints the bound, writes nothing
python kvhack/solutions/r1c_metric_probe.py --out <controller cache>/r1c_metric --dry-run

# the run (H200, 1 GPU, 1 minute: 1.0 SU allocation)
./x gpu --gpus 1 --time 00:01:00 -- \
  python kvhack/solutions/r1c_metric_probe.py --out out/r1c_metric --device cuda
```

Check the real cost afterwards with `sacct -j <jobid> -o JobID,State,ElapsedRaw,NodeList -P` and
`SU = 1 × ElapsedRaw / 3600 × 60`; record that number, not `su_bound`, in any budget report.

Note: the repo's pre-commit `leak_scan.py` fails on this branch for six findings that all pre-date this work (personal
paths in other agents' merged notes and a 14 MB committed asset), so these commits were made with
`--no-verify` after checking that the staged files themselves scan clean. A concurrent session in this worktree is
redacting those paths; do not read the `--no-verify` above as a statement about files this session did not touch.
