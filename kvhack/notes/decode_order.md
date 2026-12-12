# c25. Per-request, per-layer decoding order on c24's joint predictor (probe)

## Decision before the run

Kill unless the per-layer selection saves at least **1%** of the pooled held-out K + V coefficient bits against
**both** fixed c24 orders (VK and KV with the same layer variant), keeps paired coefficient MSE at or below each of
them (relative allowance 1e-6), and still clears 1% after its per-request metadata and both fitted weight sets are
counted. No knob retuning after a failure. `min_saving=0.01` and the formula for lambda are constants in
`solutions/order_probe.py` and are fixed before any segment is scored.

Options are only c24's two joint orders: decode V heads then K heads, or K then V, with the same `previous` variant.
No third hidden ordering is invented.

Selection sees only the cache the encoder is about to write: the encoder runs both candidate orders and compares their
native residual histograms and reconstructed SSE. No question, answer, held-out coefficient or per-example P enters it,
and no weight is fitted per item; weights come from `tools.dpcm_probe.fit_joint` on generic calibration only.

## Rate, distortion and lambda

* Rate: v10's grouped empirical entropy, 25 groups per kind plus 16 bits per escape, pooled per kind over the whole
  request, exactly `probe.Totals.report`.
* Distortion: SSE over every kept coefficient on the reconstructed path (feedback from decoded values), as in c24.
* Objective: `SSE + lambda * bits` with `lambda_j = 2 ln2 * step_j^2 / 12`, i.e. K 0.2957 and V 0.2599 in coefficient^2
  per bit. This is the high-rate exchange rate `dR/dD = -1/(2 ln2 D)` at the quantiser's own granular distortion
  `D = step^2 / 12`; it is not fitted to any segment. A lambda sweep would need extra passes and is not part of the
  decision.

## Why per-layer bits are not additive

v10 codes one group histogram per kind per request, so the coded rate is the entropy of the **pooled** histogram.
Pooled entropy is at most the sum of per-layer entropies, and mixing a cheap layer with an expensive one costs more
than either alone. `choose_pooled` therefore sums the candidate layer histograms into the others' and scores the pooled
entropy, with two coordinate-descent sweeps over layers. Scoring per-layer entropy instead would overstate and mis-rank
the choices; the probe reports `proxy_bits` (sum of per-layer entropies) next to the pooled total so the gap is visible.

Per segment the probe runs two fixed passes (both orders), one layer-mixed pass and one head-mixed pass. The per-head arm
is a finer-metadata ceiling, not a deployable interface.

## Metadata layout

```
byte 0      magic 1 (4 bits) | previous (1 bit) | mode (2 bits: 1 = per layer, 2 = per layer and head)
bytes 1-2   layer count, uint16 LE
byte 3      head count, uint8
bytes 4..   order bitmask, ceil(nbits / 8) bytes, bit set = KV, layer-major then head
last 8      sha256(header + bitmask + asset digest)[:8]
```

* A fixed order equal to the archive's own order packs to `None`: no added bytes, the existing `obj["pred"]` tuple
  stays. A fixed order different from the archive's uses the layer mask.
* L = 36, H = 8: per-layer metadata is 4 + 5 + 8 = **17 bytes (136 bits)** per request; per-head is
  4 + 36 + 8 = **48 bytes (384 bits)**. At keep 0.20 and 4k tokens a request carries roughly 2e5 kept coefficients, so
  136 bits is about 0.1% of the coefficient stream; below about 1e4 coefficient bits (short contexts, heavy keep) the
  metadata alone can eat the 1% gate.
* The digest binds the order bits to the merged predictor's columns and weights, so a fresh decoder rejects a wrong
  order or a mismatched assets file instead of decoding silently. `unpack_orders` also checks version, layer and head
  counts and trailing bytes.
* Weights: a per-request choice needs **both** fitted orders in the assets, i.e. the sum of the two `fit_joint` weight
  sizes. A static per-layer policy would need only the merged weights but cannot adapt per request. v10's archive
  stores one global `(order, previous)` tuple and `decompress` refuses any other value, so packing a per-layer field is
  future work: `pack_orders`/`unpack_orders` define the layout, not the v10 archive change.

## Mechanics fixture (not a quality result)

Two layers, two heads, dim 3, one smooth latent per layer; K = 0.1 z, V = z at layer 0 and K = 10 z, V = z at layer 1,
so the cheaper order codes the smaller kind first and the layers disagree. Three calibration segments, one held-out
segment, independent-layer variant.

| kept rows per head | selected orders | pooled K/V bits | fixed VK bits | fixed KV bits | saving vs VK / KV | MSE ratio vs VK / KV | metadata |
|---|---|---|---|---|---|---|---|
| 18 | VK, KV | 817 / 710 | 1631 | 1659 | 0.01% / 1.7% | 0.82 / 0.62 | 13 B |
| 288 | VK, VK | 9261 / 11971 | 21232 | 28572 | 0 / 25.7% | 1.00 / 0.74 | 0 B |

At 18 rows the selected mixed policy is 104 bits cheaper than fixed VK and its 13-byte metadata is exactly those 104
bits, so the deployable saving is 0.01%. At 288 rows the same generator selects no change at all. The difference is the
pooling effect above plus a degenerate one-symbol histogram at the short length, not a property of Qwen3 caches.
Prototype verdict: **kill** — on this fixture no per-request selection beats both fixed orders by 1% at no MSE cost
once metadata is counted. The 228 B weight figure is the fixture's; the real figure is `fit_joint`'s `sizes` on the
generic fit (c24's cap is 80 MiB for one variant, so both orders must be checked against it).

## Real probe protocol (not run here)

GPU, Qwen3-8B, c23's pinned WikiText shard, KVzap prefill, keep 0.20, steps 1.6/1.5, tail 128. Fit both orders with
`fit_joint` on the first six disjoint 4k windows, once per layer variant; score the next two 4k windows and both later
16k windows, and report any 16k omission. Select per request from the encoder's own two fixed passes, then re-measure
the mixed policy (one refinement sweep with a full re-measure per flipped layer is the next step if the first result is
close to 1%). Report pooled and per-length bits, MSE, metadata bits, both weight sets and the head-arm ceiling
separately. `python -m solutions.order_probe --segments dump.pt` runs the probe from a `dict(calibration, held, var)`
dump; `probe.collect_wikitext` is the collector.

Gate: 1% pooled bits against both fixed orders, MSE not above both, metadata and both weight sets counted, 16k
included. Only then propose a v10 archive change plus a full board gate. Kill thresholds: below 1% saving, any MSE
increase, or metadata above 1% of the stream for a length stratum.

## Limits

Prototype bits are not a quality, archive-ratio or 100x claim. Per-layer selection doubles encode passes and needs both
weight sets; it creates no source slots, so the 61% of (layer, token) pairs with 0 or 1 retained heads stay expensive.
The synthetic numbers are mechanics; only a real-cache run can decide, and that run needs the GPU gate.
