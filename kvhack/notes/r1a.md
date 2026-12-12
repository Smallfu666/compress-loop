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

## Measured (interactive srun, 1x H200, whole allocation 69 s of work)

Two prefill probes on generic prose, same forward for both scores: `notes/r1a_probe.py`. Text = this repo's own
markdown (public prose, no eval item). KVzap scored in the hidden dtype exactly as `v10.observe_prefill` does.

| keep | overlap(attn top-f, kvzap top-f) | mass kept by attn-mass | mass kept by KVzap | mass kept by random |
|---|---|---|---|---|
| .10 | **0.168** (16k) / **0.177** (4k) | 0.560 / 0.458 | **0.121 / 0.120** | 0.100 |
| .18 | 0.289 / 0.293 | 0.692 / 0.586 | 0.224 / 0.232 | 0.180 |
| .20 | 0.316 / 0.316 | 0.717 / 0.612 | 0.250 / 0.262 | 0.200 |

`headroom_at_0.10`: KVzap drops 87.9 % of the attention mass; a perfect ranker would drop 44.0 %. Half of the
dropped mass is recoverable (`recoverable_share_of_dropped` 0.499 at 16k, 0.384 at 4k).

Per layer at keep .10 the overlap is 0.049-0.421 (median 0.183-0.225): the miss is spread over all 36 layers, not
concentrated in a few, so a per-layer fix does not subsume it.

**Drop-if verdict: overlap 17 % < 70 % → the axis is alive; it is nowhere near the 90 % kill line.**

The uncomfortable half of the same measurement: attention mass is *more* spread than value energy (top 10 % of rows
hold 46-56 % of the mass at keep .10, vs 74.6 % of the value energy from the earlier CPU control). Even a perfect
mass ranker therefore drops ~44 % of the mass, and mass is not the same thing as "mattered for the answer" — sinks
and filler carry mass too. So the number above is an upper bound on what re-ranking can buy, not a P prediction.

Deployability is settled: mass is computable inside `observe_prefill` from the eval document's own q,k (zero side
info, question-agnostic), and this run did 4k with all 4096 queries plus 16k with 1024 strided queries in 69 s
including model load — a few seconds per item at eval time.

## Shared artifact (for the other proposers)

`out/attn_kvzap_16k.pt` sha256 `22f6e1786df4b2eb4b8364a9f30d49bf57e51ab34f9f692f75701b9eafe1071d`,
`out/attn_kvzap_4k.pt` sha256 `cce0ab9c56347b5fb57a62f9f5ec2e2aedd50588a667863fc569a48419bfec20`:
`{"kvzap": Tensor[36,8,S] f32, "mass": Tensor[36,8,S] f32, "meta": {...}}`, axes `[layer, kv_head, token]`,
`mass` = mean over the query subset of the causal softmax weight, summed over the 4 query heads of that kv head.

## Round 2 — two-tier bit allocation inside the kept set (core/ring). Verdict: drop.

Prior art first. This axis is **already implemented**: `KVH_TIERS=f:m_hi:m_lo` in `solutions/v10.py` (`_apply_tiers`)
ranks each layer+head's *already kept* body positions by score and gives the top `f` a finer step. It was measured in
round c11 at keep .20, f=.25, five arms (`notes/loop_c11.md`, `notes/log.md:82-98`): the two-tier arms gained **+0.7 P,
inside noise** (one item ≈ 1.4 points at 78 items). c11 left one quantity explicitly unmeasured: "the contest-cache
spread is unmeasured", i.e. `R = E[a²|high]/E[a²|low]`. That is the number this round measured.

### R, from real KVzap scores and real attention (one prefill, 16k, 36×8×16384, sink 4 / tail 128 excluded)

Splitting the keep-.12 kept set by KVzap score, core = top 1/3:

| quantity | core (top 1/3 by KVzap) | ring | ratio |
|---|---|---|---|
| RMS of the signed KVzap score | 1.056 | 1.985 | **R_s = 0.283** |
| RMS of the measured attention mass | 4.0e-4 | 5.3e-4 | **R_a = 0.553** |

**The sign is inverted, and that is the whole result.** KVzap scores are signed (mean −5.09, sd 2.07), so "top by
score" selects the least-negative rows, whose *magnitude* is the smallest; the ring carries ~1.8× the attention² of
the core. c11's formula uses `E[s²]` as the attention proxy, which is only valid if the score is a non-negative
attention weight — it is not.

Rate-neutral distortion, keep .12, f=1/3 (`m_coarse = m_hi^(-f/(1-f))`, so the byte total is unchanged by
construction), from `D_split/D_uniform = (f R m_hi² + (1-f) m_coarse²)/(f R + 1 - f)`:

| fine tier | R | m_hi | m_coarse | distortion vs uniform |
|---|---|---|---|---|
| KVzap core (**as specified**) | 0.553 | 0.7 | 1.195 | **1.225 → 22.5 % worse** |
| KVzap ring (inverted) | 1.808 | 0.7 | 2.041 | 1.286 → 28.6 % worse |
| attention oracle | 91.8 | 0.7 | 1.195 | 0.510 → 49 % less |

`R_a` at keep .10 is 0.632 and at keep .20 it is 0.253, so the inversion gets *worse* as keep falls — the target
regime is the least favourable one.

### The other half the controller asked for: is `c` (coefficient variance) comparable across tiers?

From `captured/generic4k.pt` + `klt_v1.pt`, per-row KLT coefficient energy after the codec's own centring and
per-head scaling (8 layers, K): p25 0.791, median 0.964, p75 1.163 → **p75/p25 = 1.47**, p95/p05 = 3.09. So `c` is
flat enough across the bulk that it cannot rescue the sign above (a 1.47× `c` advantage in the core would still leave
`R_a·c ≈ 0.81 < 1`), and c11's "comparable c" assumption is otherwise fine.

### Why this is not just "the split is wrong, invert it"

Inverting does not work either: with f=1/3 the rate-neutral constraint forces the coarse side to `m = 2.04`, and the
1.81× attention² advantage cannot pay for a 4× step increase on the other two thirds. Two tiers only pay when the
attention spread inside the kept set is large *and* correctly ranked — the oracle needs `R_a = 92`, which is three
orders of magnitude away from what the KVzap ranking provides.

**Drop-if fired: the specified allocation is predicted to make distortion 22 % worse at identical bytes, and the only
version with headroom requires ranking the kept set by measured attention, which is issue #21's mechanism and is not
mine.**

## Round 3 (r2a) — monotone recalibration of the KVzap score. Verdict: dead, and the proxy was wrong.

### What the correlation numbers said

Kept set = v10's global top 12 % by raw score, body only (sink 4 / tail 128 excluded), from
`out/attn_kvzap_16k.pt`. Within one head, Spearman(score, mass) is **+0.148** median (IQR 0.085–0.229, 6 % of the
173 heads negative) — so a single head's ordering is *not* inverted. Pooled across heads it is **−0.063**: the
inversion is a per-head scale/offset problem, exactly as the axis suspected.

| transform | global rho on the original kept set | rho on its own kept set | mass kept @ .12 |
|---|---|---|---|
| raw score | −0.063 | −0.063 | 0.147 |
| \|score\| | +0.063 | −0.353 | 0.034 |
| per-layer z-score | +0.060 | +0.076 | 0.152 |
| per-layer rank | +0.114 | +0.099 | — |
| **per-head z-score** | **+0.366** | +0.173 | **0.275** |
| **per-head rank** | **+0.343** | +0.155 | 0.271 |
| attention oracle | — | — | 0.599 |

Strictly monotone transforms cannot change a within-head Spearman by construction (the table shows +0.146…+0.166 for
all of them), so the only lever is how heads compete for the budget. Per-head normalisation passes the stated
drop-if (+0.366 > 0.3) and **doubles the retained attention mass** (0.147 → 0.275 at keep .12, 0.121 → 0.248 at .10).
Implemented as `KVH_SELNORM=head` (z-score) / `headrank` in `solutions/v13.py _select`; mechanism check on synthetic
scores with one planted head offset: raw selection gives that head 4092 of 4092 slots, per-head z-score equalises to
455–520 per head.

### What the eval said

Paired dev eval, RULER `s16` (--skip 4 --per-task 2, 26 items), identity-relative P, same assets, same steps,
keep .12, only the ranking changed:

| arm | P | ratio | max_t |
|---|---|---|---|
| `kvzap12` raw score (baseline) | **92.14** | 101.96× | 10.7 s |
| `hnorm12` per-head z-score | **47.67** | 88.56× | 11.4 s |

**A 44-point collapse, and the ratio got worse at the same kept fraction (0.1202 both arms).** Both signals say the
per-head ranking selects the wrong rows: it forces every head to keep 12 % of its own slots, and KVzap's global
ranking was right to starve some heads.

### The lesson, which matters beyond this axis

Attention mass is **not** a valid objective for a *global* budget: each head's softmax sums to one, so mass is
automatically equal across heads, and "retained mass" rewards exactly the equal-per-head allocation that destroys P.
What matters is each head's contribution to the residual stream, i.e. mass × that head's output magnitude/projection.
The proxy pointed up while the metric went down 44 points. **The same caveat applies to my r1a claim** and to any
attention-mass ranking (#21): retained mass overstates the value of a globally ranked mass selection, so r1a's
"P 94, range 91–97" should be treated as an upper bound that this experiment now makes doubtful.

Drop-if fired, on stronger evidence than the correlation criterion: the transform that satisfied the correlation
threshold made P collapse.
