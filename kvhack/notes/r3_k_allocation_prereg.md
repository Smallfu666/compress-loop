# r3 prereg — K per-coordinate step allocation in the actual coded domain

Written and committed **before** any measurement in this exploration ran. Base worktree
`$HOME/compress-loop-worktrees/autocache-r3` at `43574eba6f361594e9c1273692ec8b440680e93a`
(branch `search/controller-r3`). Assignment: `r3_k_allocation_brief.md` (controller).

## Hypothesis

**K only.** In v10's actual coded coordinate domain (RoPE-removed, per-head centered and
RMS-scaled, per-(layer,head) orthogonal basis, one uniform step per row class), replacing the
single per-class step with a **per-coordinate step vector** `Δ[l,h,c]` — chosen from the
K-side logit-weight proxy and the actual coded-domain statistics — reduces the K
logit-weighted distortion proxy by ≥15% at equal total accounted K payload, or cuts accounted
K payload by ≥10% at ≤1% proxy degradation.

Mechanism: with a per-coordinate step, rounding error power `Δ_c²` can be moved off
high-weight coded coordinates onto low-weight ones; a uniform step cannot. The existing
levers (v10's spread-based column drop, `tools/sens.py` per-layer multipliers) do not touch
the within-head coordinate axis.

## What the proxy is (and is not)

- Weight per (layer l, kv-head h, key row at position p): `W(p) = R(p)' Σ_q[l,h] R(p)`,
  where `Σ_q` is `metric.pt`'s per-(layer, KV-head) post-RoPE query second moment (mean over
  the group's 4 query heads and all tokens, /d²) and `R(p)` is the RoPE rotation at position
  `p` (rotate_half convention, `THETA = 1e6` — v10's own constant, verified below).
- Distortion proxy for a realized base-domain key error `δ` at position `p`:
  `δ' W(p) δ`. This equals `E[(q·R(p)δ)²]/d²` averaged over the group's queries, i.e. a
  **logit second-moment** proxy. It is NOT output/task sensitivity: the missing factors are
  (a) the attention probability/concentration `p_t` on the perturbed key, (b) the value
  energy under `p²` (the `M_v` term), (c) softmax renormalisation and downstream layers.
  `Σ_q` also averages queries over ALL tokens (generic attention), not only `t ≥ p`.
  Every number below is labelled with this. No P95, no output claim.
- GQA: `Σ_q[l,h]` is exactly the group aggregation for KV head `h`'s keys (4 contiguous
  query heads per KV head, Qwen3-8B: 32 q / 8 kv / d=128).
- RoPE: the captured K rows in `generic4k.pt` are post-RoPE (verified empirically before
  this prereg was finalized: fast-rotating coordinate pairs are covariance-isotropic in the
  raw rows, anisotropic after inverse rotation with `THETA=1e6`, and a wrong `THETA=1e4`
  fails to de-rotate). v10 quantizes RoPE-removed keys, so the analysis removes RoPE first
  and applies `W(p)` through `R(p)` per row position. This fixes r2's "RoPE-carrying rows"
  defect for the weight, not the missing attention/value factors.

## Coded-domain replication (all arms identical except the step vector)

Per (layer, head), from the 4096-token capture: drop the first `SINK=4` sink rows (separate
v8 stream, unchanged); body = positions 4..3967, tail = positions 3968..4095 (`TAIL=128`,
always kept, tail step = body step × `KVH_TAILSTEP=0.5`). Center `mu` per (head, coordinate)
and scale `s` per head over all non-sink rows (v10's exact formulas). Basis `B` = per-head
KLT **re-fitted on this capture** (the official assets' basis is not available to a CPU-only
proposer; both arms share the same `B`, so the allocation comparison is fair; absolute
numbers are not the shipped codec's). `y = x @ B`; column spread `v_c` = actual column std.
Quantization: `q = round(y/Δ)` (torch round-half-to-even, v10's `KVH_RND=0.5` path), clamp
±32767. Column coding/drop and rANS table grouping replicate v10's `_groups`: coded iff
`round(2·log2(v_c/Δ_c)) ≥ -4`, group = that value clamped to [-4, 20]; tail class uses its
own step and its own drop test. No shrink, no row-norm, no tiers (all off at v10 defaults).

Operating points: **primary = the shipped c2x line `KVH_STEP_K=1.6` (tail 0.8)**;
secondary = code default 0.5/0.25. Keep is fixed = all captured rows (no KVzap mask exists
in a CPU-only probe; the mask selects rows of the same positions, so per-row rate and
distortion are representative; totals scale with keep — reported).

## Rate accounting (the denominator)

Accounted K payload = order-0 empirical entropy of the coded integer symbols, pooled per
(layer, class, half-octave group) exactly over v10's table-selection units, body and tail as
separate streams — **plus all new metadata**:

- Arm A (control, v10 semantics): uniform step per class; no new metadata.
- Arm B (proposal): per-coordinate steps; new metadata = one fp16 step per (layer, head,
  coordinate) = 288 × 128 × 2 B = **73,728 B**. (Secondary: zlib size of that table.)
- Arm C (per-layer control, the sens.py axis under the same proxy): uniform step per layer,
  proxy-optimal; new metadata = 36 fp32 = 144 B (bakeable, counted anyway).

Unchanged streams (V, keep mask, sink, mu/s, ctx tables, archive) are identical across arms
and excluded from the K-only matched comparison; the end-to-end ratio effect is diluted by
them (K ≈ 45% of the K+V coefficient payload per the v10 handover). Known unpriced risks,
disclosed: the ctx-predictor conditions on `step` (bucket semantics would need a compatible
re-derivation); the rANS table pool stays bounded at 25 per (layer, kind, class) in both
arms but per-coordinate grouping may use more of those tables; the H0-of-raw-integers
estimate ignores ctx residual gains for both arms symmetrically.

## Ceiling (derived before measuring)

High-rate Gaussian model, per coordinate `c` of unit `(l,h)`: distortion
`∝ g_c Δ_c²` with `g_c = s_lh² (n_b Ḡ^b_c + 0.25 n_t Ḡ^t_c)`, `Ḡ` = row-averaged
`diag(B'W̄B)`, `W̄ = Σ_p R(p)'Σ_q R(p)` over the class's row positions; rate
`∝ h_c − ln Δ_c`. Lagrange ⇒ `Δ_c² ∝ 1/g_c`, and at matched rate:

- **D_unif / D_coord = AM(g)/GM(g)** over all 288 × 128 values of `g` (pooled), where Arm A
  is the single global step per class.
- Decomposition: `AM(g)/GM(g) = [AM_layers(mean_c g)/GM_layers(mean_c g)] ×
  [GM_layers(mean_c g)/GM_all(g)]` — the first factor is what **per-layer** multipliers
  (sens.py's axis, proxy-optimal version) can harvest, the second is what only
  **per-coordinate** steps add on top of an optimal per-layer control.

**First cheap falsifier (run before anything else):** if pooled `AM(g)/GM(g) < 1.15`, the
≥15% matched-payload proxy reduction is unreachable even in the idealized limit → stop. If
the within-layer factor `GM_layers(mean_c g)/GM_all(g) < 1.15`, the per-coordinate mechanism
cannot beat an optimal per-layer control by 15% → report negative for the mechanism (the
brief's threshold is vs Arm A, but this factor is the honest comparison against the existing
sens.py lever). Realized gains are expected strictly below these ceilings (low-rate
saturation, metadata, discrete grid).

## Measurement plan (one analytic test, one allowed corrective iteration)

1. Ceiling table from `Ĝ` only (seconds). Gate as above.
2. Grid-Lagrangian per-coordinate allocation: per (layer, head, column), a 40-point
   log-grid of steps (2⁻³..2⁷ × head-RMS units); per grid point measure realized rounding
   error power and order-0 integer entropy on a fixed row subsample (every 3rd body row, all
   tail rows); the exact discrete optimum is the per-column argmin of
   `dist_c(Δ) + λ·rate_c(Δ)` (both separable sums), with λ bisected globally so Arm B's
   accounted payload (final full-row accounting + 73,728 B) matches Arm A's within 0.5%
   (≤4 outer adjustment steps). Distortion is then re-measured exactly on full rows with the
   realized errors and the full quadratic form `Σ_r δ_r'W(p_r)δ_r` (no separability
   approximation in the reported number; the separable form is only the search's internal
   model and both are reported).
3. Arms: A (uniform 1.6/0.8, and 0.5/0.25), B (per-coordinate; matched payload → distortion
   ratio; and matched distortion D_B ≤ 1.01·D_A → payload ratio), C (per-layer uniform
   proxy-optimal, matched payload). Per-layer and pooled tables; no favorable-layer
   selection.
4. Corrective iteration (at most one, only if a specific defect is identified): e.g. finer
   grid, full-row search, or entropy-estimator bias fix. Then stop regardless.

## Decision rule (frozen)

- **Positive** (would justify a controller GPU step): at the shipped operating point, pooled
  `D_B/D_A ≤ 0.85` at accounted-payload match within 0.5%, **or** accounted
  `payload_B/payload_A ≤ 0.90` with `D_B ≤ 1.01·D_A` — with the per-layer table showing the
  gain is not carried by a handful of outlier layers, and the Arm C comparison reported.
- **Negative/stop:** ceiling gate fails, or the realized measurement misses both thresholds
  (after at most one corrective iteration), or source semantics make the result
  indefensible. A stop with a clear reason is a successful outcome.
- No expansion to V, no model fitting, no benchmark access, no P95 or 100× claims, no
  submission. `gpu_su = 0`, `dev_eval_used = false`.

## Inputs (public controller artifacts, hash-pinned)

- `metric.pt` sha256 `c6dacc4d6ecbec333485d144aface19c1b15cb2e27844f974bcd0fd9cfcf49e8`
  (controller job 1018362; `Σ_q` per (36 layers, 8 kv heads, 128, 128), float32).
- `output.json` sha256 `eabcc8871dd395fec07c1d0443c4f11031669640af831eb2676cc3f2c05c55b7`
  (manifest; its `sha256.metric_pt` must equal metric.pt's file hash).
- `generic4k.pt` sha256 `777f947bdb7cdb3745c79714ca14ec8edb2521e042ebd582bb1787993e6d00d0`
  (captured bf16 K/V, 36 layers × (K,V) × [1, 8, 4096, 128], public WikiText train text).
- Model pin: Qwen3-8B `b968826d9c46dd6066d109eabc6255188de91218` (no forward pass needed).

All three hashes re-verified inside the probe before use; the probe loads with
`torch.load(..., weights_only=True)` only. Single capture, single sequence, public train
text: calibration/proxy only, never held-out evidence.
