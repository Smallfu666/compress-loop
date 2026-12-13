# Cross-layer conditional redundancy probe (CPU prototype)

Question: after h20c has quantized layer `l`'s K/V into KLT coefficients, how much of layer `l+1`'s
original KLT coefficients does one fixed linear map recover? This is a redundancy probe. It stores no
residual, drops no coefficient and changes no archive byte, so a high R^2 is a necessary condition for a
future conditional coder, never a measured saving.

`kvhack/solutions/layerpredict_probe.py` is the probe; `kvhack/tests/test_layerpredict_probe.py` is its CPU
contract. The GPU entry in the same file (generic public text only) was written and reviewed, **not run**:
there is no measured Qwen3-8B number yet. The CPU suite also runs one tiny Qwen3 collect on CPU; that proves
the plumbing (device boundary, sampling, alignment), not the GPU path and not a Qwen3-8B R^2.

## Formula

For a transition `l -> l+1`, kind `j` (K or V), head `h`, with the two layers' body token positions
`R_l(h)` and `R_{l+1}(h)` (sinks excluded), let `C = R_l(h) ∩ R_{l+1}(h)` be the shared positions. On `C`:

```
Y = ((x_{l+1} - mu_{l+1,j,h}) / s_{l+1,j,h}) @ B_{l+1,j,h}          # target's original coefficient
X = ((x_hat_l   - mu_{l,j,h})   / s_{l,j,h})   @ B_{l,j,h}          # previous layer, as decoded
W = argmin_W ||Y - X W||^2 + lambda ||W||^2 = (X^T X + lambda I)^-1 X^T Y
R^2 = 1 - sum ||Y - X W||^2 / sum ||Y||^2                           # held-out rows
```

- `x_{l+1}` is layer `l+1`'s cached K (de-rotated for K) or V; `x_hat_l` is the tensor `v10.decompress`
  actually returns for layer `l`, re-projected through the same stored `mu/s/B`. The rANS symbols, the
  column mask and the shrink are already inside `x_hat_l`; the probe never substitutes the clean tensor for
  it. A `clean` variant uses `x_l` instead, only as an upper bound.
- One `W` per `(transition, kind, head)`, full 128x128, no rank truncation. `lambda = rho * tr(X^T X) / d`;
  `rho` comes from a fixed grid, chosen per kind on an inner split of the **fit** segments.
- The reference prediction is zero, which is the codec's per-head mean: `mu` centers each head over the
  body tokens. `R^2` pools `E` and `Y^2` over held-out rows and pairs, so high-energy pairs count more. The
  centered variant `1 - E / sum (Y - mean Y)^2` is reported as a secondary check, because selection can
  shift the selected rows' mean away from zero.
- Coverage is reported separately: `|C| / |R_{l+1}(h)|` per transition. Rows the previous layer never kept
  have no decoded `X`, and are excluded from the fit and the score, never imputed.

## Calibration and held-out separation

- Fit contexts: generic public text only (the `tools/fit_basis.plan` path: Wikitext-103, fineweb-edu,
  ultrachat-200k). Never RULER, LongBench, MRCR, official or hidden data.
- Fit segments alternate between the inner-fit and inner-validation halves. `rho` is chosen on that inner
  split; `W` is then fitted on all fit segments. Held-out segments are disjoint contexts, used once, only
  to score. Held-out rows never fit `W`, `lambda` or a rank. The unit test passes deliberately poisoned
  held-out statistics and asserts `W` and `rho` are bit-identical.
- The probe's statistics are sufficient statistics (`X^T X`, `X^T Y`, `Y^T Y`, `sum Y`, `n`), accumulated
  in float64. R^2 from those statistics is cross-checked against the direct residual in the tests.

## Why this is not the dead joint low-rank idea (#40) and not cross-token prediction

- #40 fitted one shared low-rank basis over K and V jointly and projected every vector onto it. Its
  decoder used only that basis, never the previous layer. This probe is conditional across layers: the
  input is the previous layer's decoded coefficient and the output is the next layer's coefficient, with a
  separate fixed matrix per transition, kind and head. It adds no shared basis and no rank knob.
- Cross-token prediction predicts position `t+1` from position `t`. Here `X` and `Y` sit at the **same**
  token position in different layers. No temporal or multi-layer window is used; exactly one previous
  layer, as the task requires.

## Risk: the target row may be absent from the previous layer

h20c keeps a different selected map per layer (one global KVzap budget, plus 4 sinks and a 128-slot tail per
head), so `C` is generally a strict subset of `R_{l+1}(h)`. The probe scores only `C` and reports the
coverage, which is an upper bound on what a conditional coder could use. A future coder still has to decide
what to do with the missing rows: store them, fall back to zero (the current codec), or predict the target
map from the previous layer's decoded state. None of that is measured here. The current format does
transmit the target map, so using it at decompress is not an oracle, but it is per-item metadata the probe
does not count.

## Serialization bound (arithmetic, not a measured archive)

Qwen3-8B: 36 layers, 8 KV heads, head_dim 128; h20c uses the head-unit basis, so one matrix per
`(transition, kind, head)`:

| dtype | matrices | bytes/matrix | total | headroom under 100 MiB |
|---|---|---|---|---|
| fp16 | 35 x 2 x 8 = 560 | 128x128x2 = 32,768 | 18,350,080 B = 17.50 MiB | 67,127,456 B = 64.02 MiB |
| int8 + fp16 column scale | 560 | 16,384 + 256 = 16,640 | 9,318,400 B = 8.89 MiB | 76,159,136 B = 72.63 MiB |

Existing fixed assets: KVzap-Linear head 4.7 MB + per-head int8 basis about 14 MiB = 19,380,064 B
(18.48 MiB). The budget line is the head-only 100 MiB cap. The table adds **0 bytes per item**; the probe
does not add or remove anything from the archive.

Not counted: the per-item selected-map pack, actual rANS payload bytes, any P (perplexity/quality) or
timing evidence. The prototype has none of them, and the arithmetic above is not an archive measurement.

## Fresh-review fixes

- **Device ownership.** `Stats` owns CPU float64 accumulators. `Stats.add` detaches and casts at that
  boundary, so `collect` can hand it CUDA coefficients without moving the fit or the table. A CUDA test is
  marked skip when no GPU is present; the tiny CPU collect is explicitly not GPU proof.
- **`per_segment` is used.** `tools.fit_basis.plan` returns `(ids, sampled_positions)`: the positions are
  absolute in the prefilled context (its HEAD offset included), not a shortened context. `collect` filters
  each head's selected body rows with `nsink + row in sampled_positions` before `_layer_coeffs`, and keeps
  the packed-index map so the decoded block is read in `v10.decompress` order. `mu/s` and the KLT domain
  stay the codec's full-body values; sampling restricts the sample, not the transform. `collect` also
  passes `logits_to_keep=1`, and refuses a plan whose HEAD does not equal the codec's `nsink`.
- **Absolute raw indexing.** `_layer_coeffs` reads the clean cache at `nsink + row` (rows are
  body-relative, `raw` is the full cache) while the packed decoded block stays at `nsink + pick`. The
  regression test uses `nsink=4` and body rows 0/4/7 (absolute 4/8/11) so token 0 cannot stand in for
  token 4; RoPE uses the same absolute positions for both reads.
- **Coverage denominators keep zero-row pairs.** Group coverage sums every held-out
  `(transition, head)` target row, including a pair whose common rows are empty. Such a pair contributes
  no R^2, but its target rows stay in the unscored denominator; a per-pair row still shows that pair's
  own ratio. The regression is 2/10 global against a positive-numerator-only 2/4.
- **Conditional R^2 is labelled and fenced.** The score is only over shared selected positions. If any
  held-out pair has rows but no fitted matrix, `run_probe` raises instead of pooling the remaining pairs
  into an "overall" number. Every group reports `n` and coverage; `by_kind` and `by_transition` carry the
  shared-row counts, and the report states the unscored row count/fraction separately. The missing rows'
  Y energy is **not** measured (the probe never computes those coefficients), so no coverage-adjusted R^2
  is invented. The stdout summary prints held-out coverage only.

## Remaining uncertainty

The tool measures a conditional upper bound on shared positions, not an archive. It cannot yet tell the
actual archive bytes, P or time: the residual coder, the per-item selected-map pack and the missing-row
fallback all need their own budget. Sparse selected maps make the conditional coverage smaller and the
fallback larger; that trade still has to be rebudgeted. No quality claim is made.

A small GPU smoke can validate the device plumbing and measure compress/decompress time, but a few
segments leave far fewer than 128 shared rows per pair, so its R^2 is not evidence. The full sampled
budget is needed before any R^2 or termination decision.

## Termination candidates for the next (GPU) probe

- Held-out decoded-X R^2 `< 0.6`: drop the idea for this transition set.
- `0.6 - 0.8`: insufficient for a 150x claim. It is also not a 100x proof; the residual entropy, the
  missing-row fallback and the per-item metadata all still have to be paid for.
- Even `R^2 ~ 0.8` is only an optimistic necessary condition for 150x. No saving is claimed before an
  actual archive measurement.

## How to run (future, GPU; not run by this job)

```bash
# h20c settings, generic text only, one clean and one decoded-X map from the same segments
KVH_KEEP=0.20 KVH_STEP_K=1.0 KVH_STEP_V=1.5 \
  python kvhack/solutions/layerpredict_probe.py --assets "$KVH_STORE/assets_head.pt" \
  --out out/layerpredict.json --segments 40 --per-segment 1024 --layer-step 4 --hold-every 5 --mode both
```

The script prints and writes coverage, `rho`/inner R^2, per-variant pooled and per-kind R^2, the
per-pair N/E/denom, R^2 quantiles per kind, the cross-variant lines (`fit_clean_eval_decoded`,
`fit_decoded_eval_clean`) and the byte arithmetic. `predict_coeffs(prev_coeff, w)` is the only helper a
future decompressor needs: it takes the previous decoded coefficients and the fixed table, and nothing else
(no model, query, network or unquantized cache).

Criteria: CPU only, no GPU preregistered. The R^2 on Qwen3-8B is **unmeasured** until that run happens.
