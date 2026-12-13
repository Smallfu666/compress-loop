# r3 report — K per-coordinate step allocation: positive at the proxy level

Prereg: [r3_k_allocation_prereg.md](r3_k_allocation_prereg.md) (committed at `eeb2798`, before any
measurement). Probe: `../solutions/r3_k_allocation_probe.py`; tests:
`../solutions/test_r3_k_allocation.py` (16 CPU tests, all green); raw numbers:
[r3_k_allocation_result.json](r3_k_allocation_result.json). `gpu_su = 0`, `dev_eval_used = false`,
CPU wall 131 s for the final run plus ~1 s of tests. Branch `search/controller-r3`.

## Answer

**Yes at the proxy level, with margin on both pre-registered thresholds** — a per-coordinate K
step vector in v10's actual coded domain beats the uniform per-class step by **31.1 %** on the
K logit-weighted distortion proxy at matched accounted K payload, or cuts accounted K payload by
**28.4 %** at matched proxy (≤1 % degradation). The pre-registered stop conditions were not
triggered: the ceiling gate passed and both realized thresholds were met on the first corrected
run. This is **not** an output-quality claim and not a candidate; it justifies at most a
controller GPU step (see "What would justify more work").

| arm (shipped operating point, K step 1.6 / tail 0.8) | accounted K payload | proxy distortion | ratio vs A |
|---|---|---|---|
| A — v10 uniform per class (control) | 15,850,790 B | 3660.03 | 1 |
| A — code default 0.5/0.25 (reference) | 40,188,626 B | 566.62 | 0.155 |
| **B — per-coordinate, matched payload** (λ=2.5e-5) | 15,827,856 B (incl. 73,728 B meta) | 2521.49 | **0.689** |
| **B — per-coordinate, matched distortion** (λ=4.2e-5) | 11,344,889 B (incl. meta) | 3672.49 | 1.003 |
| C — per-layer uniform, proxy-optimal, matched payload (λ=3.7e-5) | 15,812,386 B (incl. 144 B meta) | 3512.44 | 0.960 |

Thresholds (prereg): ≥15 % proxy reduction at matched payload — **met** (31.1 %, payload matched
to 0.14 %); ≥10 % payload reduction at ≤1 % degradation — **met** (28.4 % at +0.34 % proxy).

Per-layer (no favorable selection; all 36 in the JSON): B's distortion ratio min 0.339, median
0.739, max 1.224; 29/36 layers ≤0.85, 31/36 ≤1.0. Five layers regress — 35 (+22 %), 6 (+19 %),
1 (+15 %), 10 (+15 %), 2 (+12 %) — and the same layers regress *worse* under the per-layer
control C (35: +71 %, 2: +56 %, 6: +49 %), so the regression is a property of the proxy's
weights in those layers, not of the coordinate mechanism. B also redistributes payload across
layers (per-layer payload ratio 0.59–3.13) because the global Lagrangian water-fills across all
288 units; the pre-registered match is on the pooled K payload.

## Why the mechanism beats the existing allocation levers

Ceiling (high-rate model, pre-registered): pooled `AM(g)/GM(g) = 1.735`, decomposing into a
**between-layer factor 1.090** — everything per-layer multipliers (`tools/sens.py`'s axis) can
harvest — and a **within-layer factor 1.592** that only per-coordinate steps can touch. The
realized numbers follow the same ordering: the proxy-optimal per-layer control C buys only 4.0 %
pooled (its own median layer *regresses* 17 %), while B buys 31.1 %; the incremental value of
the coordinate axis over the best per-layer control is 0.689/0.960 = 0.718, i.e. **28 points of
the 31**. v10's existing spread-based column drop is variance-driven and binary; the coordinate
step is weight-driven and graded — it drops low-`g` columns entirely and refines high-`g` ones.

Two things `sens.py` has that this proxy does not, stated plainly: its multipliers are fitted by
**actual continuation KL** (true output sensitivity, including the V side and downstream layers)
and are clamped to [0.5, 2.5]; my C arm is the *unclamped, proxy-optimal idealization* of that
axis, i.e. its ceiling under this proxy — and that ceiling is 4 %, so the coordinate mechanism is
not repackaging the layer lever. Conversely, what B wins is won on a logit proxy that sens.py's
KL measurement does not validate.

## Fidelity of the measurement

- **Coded domain replicates v10 exactly** at `KVH_RND=0.5`: inverse RoPE (`THETA=1e6`), per-head
  center + one RMS per head, per-(layer,head) orthogonal basis, round-half-to-even, ±32767 clamp,
  the spread-based column drop and half-octave table grouping of `_groups` (pinned by tests
  against v10's own methods on a bare `KVCompressor`), body/tail split (SINK 4, TAIL 128, tail
  step ×0.5). Differences from the shipped codec, all disclosed in the prereg: the basis is
  re-fitted on this capture (both arms share it), the column spreads `v_c` are the capture's own
  (the assets' fitted spreads are the shipped stand-in), and keep = all 4,092 non-sink rows (no
  KVzap mask exists CPU-only; per-row rate and distortion are representative, totals scale).
- **Rate accounting**: order-0 empirical entropy of the actual integers, pooled per
  (layer, class, half-octave group) over the layer's 8 heads — v10's own table-selection units —
  body and tail as separate streams, **plus all new metadata** (73,728 B fp16 step table for B,
  counted; 144 B for C, counted). Symmetric across arms. The official stream's ctx-predictor
  gains are *not* modelled for either arm (disclosed below).
- **Distortion**: the exact realized-error quadratic form `Σ_r δ_r' R(p_r)' Σ_q R(p_r) δ_r` on
  full rows — no separability approximation (the search's internal separable model matches the
  exact form to 0.1 % on the final arms: 0.9999 A, 0.998 B, which is also the bound on the
  search-model error).
- **RoPE/GQA semantics**: the captured rows are post-RoPE (verified by the pair-isotropy
  signature before the prereg was frozen; a wrong `THETA=1e4` fails to de-rotate); the weight
  applies `Σ_q` through each row's own rotation `R(p)` in the RoPE-removed domain v10 quantizes.
  `Σ_q[l,h]` is exactly the 4-query-head GQA group aggregation for KV head h's keys. The
  position-sum algebra (`Σ_p R'Σ_qR` via shared cos/sin coefficient matrices) is pinned to
  brute force at 1e-12 by tests and a probe self-check.
- **Allocation search**: per (layer, head, column) exact discrete Lagrangian over a 40-point
  log-grid (2⁻³..2⁷ head-RMS), distortion and rate measured on realized quantizations of a
  fixed row subsample; one global λ bisected so the *final full-row accounted payload* matches
  Arm A within 0.3 % (landed 0.14 %). This is the per-coordinate optimum up to grid resolution
  and the separable search model — not an optimistic unimplemented quantizer.

Three defects were found and fixed before any number was believed (the run history is in the
worktree): a Gsum einsum in the wrong frame (diag(BWB') vs diag(B'WB)), a spurious row-count
factor in the separable search model, and an inverted bisection direction in the
matched-distortion arm. A regression test (`test_separable_model_matches_exact_distortion`)
now pins the first two; the exact-distortion path was correct throughout (validated against
hand computations and the identity-weight energy case).

## Metadata sensitivity at the real keep

The fp16 step table is 0.47 % of the K payload at this all-rows capture, but **2.07 %** at the
shipped keep 0.2 (K payload ≈ 3.57 MB at 4k). Recomputing both thresholds with the keep-0.2
metadata charge, using the measured local slope of the distortion–payload curve: the
matched-payload distortion ratio becomes ≈ **0.70** (29.6 % reduction, still ≥15 %) and the
matched-distortion payload ratio ≈ **0.73** (26.8 % reduction, still ≥10 %). Both thresholds
survive with margin.

## What this does not establish

- **The proxy is a logit second-moment, not output/task sensitivity.** The missing terms are the
  attention probability on the perturbed key (r2's positive concentration; under r2's
  per-(layer,head)-scalar model it would rescale a head's whole `g` — changing the cross-head
  budget split but not the within-head step *shape* — though the true `Σ_t p_t² q q'` reweights
  the query distribution itself and could shift shapes too), the value energy under `p²` (`M_v`
  was not used), softmax renormalisation, and all downstream layers. Queries are averaged over
  all tokens (generic attention), not only `t ≥ p`. No P95, no ratio, no 100×, no benchmark
  claim of any kind follows from these numbers.
- Five layers regress on the proxy, and the per-layer control regresses them harder; a real
  continuation-KL check must decide whether those layers' proxy weights are simply wrong.
- Single public WikiText train capture, one 4k sequence, no keep mask, re-fitted basis, H0 rate
  accounting instead of the ctx-coded stream. The ctx-predictor (c26–c29) conditions on the
  row's *step* (bucket locations, same-token/neighbour predictions in step units); per-coordinate
  steps need a compatible re-derivation of those buckets — a real redesign cost that this
  analysis deliberately did **not** price, per the brief. The rANS table pool stays bounded at
  25 per (layer, kind, class) in both arms, but B uses more of those tables than A.
- The end-to-end ratio effect is diluted: K is roughly 45 % of the K+V coefficient payload
  (v10 handover), and the keep mask, sink rows and archive streams are unchanged. A 28 % K cut
  is ~13 % of the K+V coefficient payload before those streams — not claimed as a ratio number
  here.

## Ceiling / drop-if (for the controller)

If a later continuation-KL or dev measurement shows the K logit proxy's *within-head* structure
does not track real output sensitivity, the mechanism is dead regardless of these numbers: the
between-layer factor is only 1.09, so almost all of the gain is the within-head coordinate
reallocation. The cheapest kill test is exactly the one that killed r1b-style global
coarsening: implement per-coordinate steps (with a ctx-compatible bucket re-derivation or with
`KVH_PRED` disabled for that arm) at matched accounted K payload on a handful of 4k items and
read continuation KL / P, not the proxy.

## Artifacts

- Inputs (hashes re-verified inside the probe before use, `torch.load(..., weights_only=True)`):
  `metric.pt` `c6dacc4d6ecbec333485d144aface19c1b15cb2e27844f974bcd0fd9cfcf49e8`,
  `output.json` `eabcc8871dd395fec07c1d0443c4f11031669640af831eb2676cc3f2c05c55b7`
  (whose `sha256.metric_pt` matches), `generic4k.pt`
  `777f947bdb7cdb3745c79714ca14ec8edb2521e042ebd582bb1787993e6d00d0`.
- `python kvhack/solutions/test_r3_k_allocation.py` — 16 tests, green (run with the repo's CPU
  torch venv).
- Reproduce: `python kvhack/solutions/r3_k_allocation_probe.py --metric …/metric.pt --manifest
  …/output.json --capture …/generic4k.pt --out r3_k_allocation.json` (≈131 s CPU, no GPU).
