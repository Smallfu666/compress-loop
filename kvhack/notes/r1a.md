# r1a — selection quality: attention mass vs KVzap (round 1)

## What was asked

Replace KVzap's predicted-attention score with the attention mass a slot actually receives (mean over the
document's own causal queries), and answer one question before any GPU: **how much of the high-attention mass does
KVzap's top-10% miss?** Drop-if: overlap > 90% → axis dead.

## What blocked the measurement

`captured/generic4k.pt` holds `[(K, V)] * 36` only (sha `777f947b…`, verified). It has **no hidden states and no
queries**:

```
d.keys() -> schema, kind, layers, context_length, source, model_revision, limit
d["layers"][0] -> (Tensor(1,8,4096,128), Tensor(1,8,4096,128))
```

* KVzap-Linear scores `w[l] @ hidden_state` — hidden states are not in the file.
* attention mass needs `q` (queries) — not in the file.

So the brief's CPU control cannot be computed from this file by any rearrangement. A CPU forward of Qwen3-8B would
supply both (16 GB bf16 vs 19 GB available on a 3060 already at load 9.6) — declined as unsafe for the shared host,
and the GPU round was paused by the controller.

## CPU numbers that the captured KV does support (energy-retention proxy)

Question: at keep .10, how much does the *choice* of ranker matter? Using row value energy
`‖v_t − mean_h v‖²` over the body (36 × 8 × 3964 rows, sink 4 / tail 128 excluded) as the damage weight:

| keep | oracle (best possible) | key-norm ranker | random | overlap(key-norm, energy) |
|---|---|---|---|---|
| .10 | **0.746** | **0.0024** | 0.100 | **0.0013** |
| .18 | 0.877 | 0.0366 | 0.180 | 0.067 |
| .20 | 0.897 | 0.0470 | 0.200 | 0.082 |

Command: `uv run --frozen python - <<'PY' …` loading `generic4k.pt`, `kn = ‖k_t‖`, `ve = ‖v_t − mean‖²`, global
top-`f` of each, fraction of total `ve` retained. Raw: `/tmp/r1a_cpu_proxy.json`.

Two facts, both about the axis rather than about KVzap:

1. **Energy is very concentrated at keep .10**: 10 % of rows hold 74.6 % of it. A correct ranker is worth ~0.75 of
   the signal; a random one 0.10.
2. **The cheap KV-only saliency is nearly disjoint from it**: key norm keeps 0.24 % of the energy and overlaps the
   energy ranking on 0.13 % of slots at keep .10. Ranker choice at low keep is not a marginal refinement — a wrong
   linear signal loses essentially everything. That is consistent with "keep .10 with our ranker collapses", and it
   is why the KVzap-vs-mass overlap number actually decides the axis.

## The ranker is implementable at eval time with zero side information

`harness.py` calls `observe_prefill(li, hidden_states, query.clone(), key.clone(), value.clone())` with the **full**
prefill `q, k` (only `compress()` gets the last 64 queries). So attention mass

```
A[l,h,t] = Σ_{q≥t} Σ_{qh∈group(h)} softmax(q·k/√d)[t] / n_q
```

can be computed inside `observe_prefill` on the eval document itself: question-agnostic, no side info, no asset
change, decode untouched (the keep mask already travels in the stream). Cost is `L·H·g·n²·d·2` ≈ 4.9 TFLOP at 4k
(~10 s on H200, but ~160 s at 16k), so a query subsample (e.g. the last 512 queries) is the sane variant.

## Ready to run

`notes/r1a_probe.py` (committed, not yet run) does exactly the shared measurement in one prefill and prints JSON:
per-`(layer, head, token)` KVzap score and attention mass from the same forward, top-`f` overlap, mass retained by
each ranker, oracle headroom, and per-layer breakdown. Hand it to whoever runs the shared measurement; it needs
only the model and reads no eval data.
