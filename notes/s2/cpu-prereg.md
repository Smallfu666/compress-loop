# S2 CPU addendum — written before the CPU run (ds-SC2, 2026-12-13)

Brief: CPU diagnosis, 0 GPU, 50-minute box, 1 layer / 8 heads / 512 tokens. Deliverable `reports/sc2_gradient.json`.
This is a **screening** run. It can kill the axis; it cannot promote it to a submission on its own.

## Deviations from notes/s2.md, and why

1. **Model `Qwen/Qwen3-0.6B`, not 8B.** 3060 has 17 GB available and 9.8 GB of swap already in use; Qwen3-8B is
   16.4 GB in bf16 and 32 GB in fp32, and one 8B forward+backward at 512 tokens on 2 AVX2 threads is tens of minutes.
   Qwen3-0.6B has the structure the brief asks for: 28 layers, **8 KV heads**, head_dim 128. Layer 0 is measured.
2. **The shipped KVzap probe cannot be applied to 0.6B** (its `input_dim` is 4096; Qwen3-0.6B hidden is 1024).
   So the "is it the same signal as KVzap" question is answered with a **form-matched proxy**, stated as such:
   a per-layer `Linear(hidden → 8 heads)` fitted at the *same tap point* KVzap reads (the `self_attn` module input,
   i.e. post-`input_layernorm`), and scored on **held-out items**. Two fits, both reported:
   - `probe→grad`: ridge fitted to the gradient target. This is the **upper bound on any linear read** of the hidden
     state, i.e. the most favourable possible KVzap. If even this cannot reproduce the gradient ranking, no probe of
     KVzap's shape can, and the gradient is not a hidden-state linear functional.
   - `probe→damage`: ridge fitted to the measured removal damage, which is the target family KVzap is trained on
     (KVzap is "a fast approximation of KVzip+", per its model card). This is the operational question.
   Caveat that must travel with every number: a 1536-sample ridge is a *weak* stand-in for a probe trained on 1.2 M
   samples, which biases `probe→grad` **toward looking unable** to reproduce the gradient, i.e. toward a false
   PROMISING. That bias is why `probe→grad` (upper bound) governs the DEAD rule, not the fitted probe's raw quality.
3. **Damage is measured on one item, signals on three.** Cheap parts (gradients, probes, per-layer correlations) run on
   3 RULER items; the ablation forward is ~2.9 s each at 512 tokens, so only `niah_single_1:0` gets measured damage,
   with a wall-clock budget knob that truncates sampling rather than overrunning the box.
4. **Ablation by additive mask, guarded at position 0.** Row (h,t) is removed by adding `-1e9` to column t of a
   float causal mask, which underflows to exactly a_t = 0. Removing a row at t = 0 leaves query 0 with no key at all
   (0/0 in both paths), so **position 0 is excluded from every sampled set**; all other rows are exact.

## What decides what

| reading | rule |
|---|---|
| rho(`probe→grad`, gradient) held-out | **> 0.8 → DEAD** (a linear hidden read reproduces the ranking) |
| rho(gradient, `probe→damage`) held-out | reported; the operational "is KVzap already this" number |
| cov_grad = Σ_{top3% grad} d / (nrow·mean_uniform d) | brief's rule: **> 0.40 with rho < 0.5 → PROMISING**, < 0.20 → DEAD |
| `set_grad / set_random` (joint 3 % removal) | decision-relevant companion; additivity is known to fail (s2.md dev. 1) |
| rho(gradient, norm), rho(gradient, attention mass) | if > 0.9 the axis is dead for a cheaper reason |

Exactness of the gradient is checked by central finite difference on 3 random (layer 0, head, token, dim) entries of k
and v, through the same forward that produced the analytic gradient; the relative error is reported, not asserted.

Nothing here is a claim about Qwen3-8B, and nothing here is a submission. No GPU is used.
