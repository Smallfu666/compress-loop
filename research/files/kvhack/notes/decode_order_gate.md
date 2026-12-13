# Decode-order gate on actual generic caches (c25 probe)

Criteria: Compare two fixed joint-predictor orders against per-layer/per-request selection on held-out generic caches, max 10 SU. Advance only if selection beats both fixed orders by ≥1% pooled bits with matched MSE and the asset limit; otherwise stop. No official submission or ratio claim from entropy alone.

## What this changes

c23's V→K best fixed order saves 9.8%, under the 10% threshold. This probe does not change its ridge weights,
floating-point operator or c24's full gate; it asks whether choosing between those same two orders per layer/request
recovers additional redundancy that a single global order misses. The per-head line is only a finer upper bound with
more metadata, not a deployment claim.

The c24 pooled histogram is important: mixing orders across layers can increase actual entropy even if each layer is
locally cheaper. The test therefore computes the same pooled symbols rather than adding independent-layer estimates.
A fixture that does not improve this true measure is a negative result, not simple coding noise.

## Frozen protocol

Fit both legal orders (`VK`, `KV`) on the first six disjoint 4k WikiText contexts using c24's fixed ridge/
presence/missing-slot feedback, weight rounding, and independent-layer mode. No previous-layer variant, labels,
RULER, LongBench, MRCR or official data/query is used.

Evaluate on the next four disjoint 4k and two disjoint 16k contexts. For each, record both fixed order curves and
per-layer/per-request choice against the same predicted/layer masks. `λ=2 ln(2)·step^2/12`, matching the current
rate-error units, and K1.6/V1.5. The selection is based on the cache itself, not answers or P. Per-head choice uses
the same formula but includes its larger metadata, and is an upper bound only.

The driver reuses the existing `fit_joint` and `probe_segments` implementations rather than inventing another
DPCM/histogram pipeline. Only small JSON metrics are written: no raw KV or large training tensors/dicts are saved.

## Gates

Advance beyond this proof of mechanism only if all are true:
1. Per-layer/per-request selection's real pooled bits, **including metadata**, are at least **1% below both fixed orders**.
2. MSE per kind is not above the corresponding fixed order beyond the already specified exact comparison allowance.
   Per-kind source and index correctness, nonempty held-out sets, and per-transition n/coverage are required.
3. Both order variants' weight bytes plus required metadata are counted; all fixed and existing assets fit the 100 MiB
   task cap. Approximate or arithmetic-only weights must be labelled as such, and the actual artifact/packer review
   receives them if there is a pass.
4. Standard flow errors are not quality results. No full board run, large symbol dump or retry occurs from this probe.

Failure of any one is a kill for this ordering axis. In particular, no adding extra orders, changing the histogram to
make the metric better, or allowing individual layers to look cheaper when their mixture costs more. A pass does not
establish a codec gate or 100x; it only authorizes a reviewed per-layer archive extension and full paired evaluation.
