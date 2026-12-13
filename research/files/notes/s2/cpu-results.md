# S2 CPU screen — result: DEAD on the rule, and the gradient is not certified

ds-SC2, 2026-12-13. Branch `research/ds-latent`. CPU only, 0 GPU, 0 SU. 16 min of compute.
Deliverable `reports/sc2_gradient.json`, raw `out/s2/cpu/results.json`, code `notes/s2/cpu_probe.py`.
Pre-registered in `notes/s2/cpu-prereg.md` before the run.

## Verdict

**DEAD on the pre-registered rule** (rho(probe→grad) = 0.377 < 0.5, cov_grad = 0.0215 < 0.20), **with two
contradictions that must be read before anyone re-tries this axis.** Do not spend the 6 SU.

## The numbers

Qwen3-0.6B, 28 layers, **8 KV heads**, layer 0, 512-token RULER contexts, fp32, 2 threads. Gradient = one backward on
the mean next-token cross-entropy with K/V detached to leaves inside the attention function.

**Gate 1 — is it a KVzap-shaped signal?** No. A per-layer `Linear(hidden → 8 heads)` at KVzap's own tap point, fitted
with kernel ridge to the gradient itself (the most favourable possible linear read) and scored on held-out items:
**rho = 0.377** (0.406 / 0.453 / 0.271 per held-out item; flat over λ from 1e-4 to 10). In-sample is 0.40 / 0.53 / 0.88,
so the fit is not broken — the gap is the signal being context-specific. Cheap baselines: rho(grad, ‖kv‖) ≈ 0 (−0.15
to +0.08), rho(grad, attention mass) = 0.28–0.47, rho(grad, Wanda) = 0.87–0.99 (the two gradient forms are redundant).

**Gate 2 — does the top 3 % carry the damage?** Both readings were measured on `niah_single_1:0`; base loss 0.368 nats,
4096 rows, 123 selected, ablation path reproduces the loss to 3e-8, batch noise sd exactly 0.

| reading | value | random | ratio |
|---|---|---|---|
| additive: `cov_grad` | 0.0215 | 0.0300 | **0.72× (below random)** |
| joint 3 % set removal | 0.2949 | 0.0823 ± 0.0289 (8 sets) | **3.58×, 7.4 σ** |
| joint, Wanda set | 0.4921 | same | 5.98× |
| joint, probe→grad set | 0.1930 | same | 2.35× |
| joint, ‖kv‖ set | −0.0073 | same | −0.09× |
| joint, attention-mass set | −0.0078 | same | −0.10× |

The two readings disagree in sign. Per-row damage is not additive in this context (the same non-additivity flagged in
`s2.md` deviation 1): the gradient's top rows are individually *below* average yet cost 3.58× a random set when removed
together. Both are reported; neither is a contest score.

## The blocking defect: the gradient is not dL/dkv

A converged central finite difference (stable to 3 significant figures over eps = 1e-1 … 1e-3) on the four
largest-magnitude entries disagrees with autograd by **1.18×, 1.75×, 2.35×, 5.33×**. Autograd's value is always the
smaller one, i.e. it is a **partial gradient**.

Ruled out, each by a direct test:

- **sdpa backward** — the same 5.33× appears with a fully explicit matmul+softmax attention.
- **GQA / repeat_kv** — isolated sdpa+GQA+bool-mask backward matches FD at n=512, hq=16, hk=8.
- **a wrong tensor** — the detached leaf is bitwise identical to the key the forward uses (max |diff| = 0.0).
- **noise** — batch sd 0.0, and the FD is converged, not truncation.
- **two forward passes** — 28 attention calls for 28 layers, one pass.

So something in the model graph is a stop-gradient (the `kernels` package wraps `Qwen3Attention.forward`, see
`site-packages/kernels/_internals/layer/layer.py:616`), and this report's rho and rankings are rankings of that
partial quantity. That is why the verdict is DEAD **as implemented**, not DEAD as an idea.

## What this does not show

Nothing about Qwen3-8B (3060 had 17 GB free, 9.8 GB of swap already in use). One layer of 28, one measured item of
three, and layer 0 is the least contextualised layer in the model. The KVzap comparison is a form-matched refit — the
shipped `nvidia/KVzap-linear-Qwen3-8B` probe has `input_dim` 4096 and no Qwen3-0.6B variant exists. The cost of the
backward at 16k × 36 layers is not measured.

## Next (CPU only, no GPU)

1. Find the cut: compare dL/dhidden at layer 0 against the same finite difference. If that also disagrees, the cut is
   downstream of attention, not in the k path.
2. Then repeat gate 2 on `qa_1` (loss 3.03, where there is headroom) and on layers 0/18/35 before any GPU request.

## Reproduce

```bash
export TMPDIR=$HOME/tmp OMP_NUM_THREADS=2
S2_NTOK=512 S2_NUNIF=32 S2_NRAND=8 S2_OUT=out/s2/cpu .venv/bin/python notes/s2/cpu_probe.py   # 16 min
.venv/bin/python notes/s2/make_report.py                                                        # writes the report
```

`pyarrow` was installed into this worktree's `.venv` to read the RULER parquet (it was not a declared dependency;
`pyproject.toml` and `uv.lock` are untouched).
