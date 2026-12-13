# r3c — mixed ranking: attention mass × value energy

Axis: rank the kept slots by `mass^a * value_energy^b` instead of by attention mass alone, at keep .12.
Verdict: **the drop-if did not fire and the axis is real but small** — mixing cuts the dominant dropped-row damage
term by 11.6–12.9% relative to pure attention, which is worth roughly +1 to +2 P, under the ±2.5 P single-slice
noise floor. No GPU was spent; the arithmetic below decided the size of the effect before an eval could.

## What was measured and on what

| input | file | note |
|---|---|---|
| value/K rows | `captured/generic4k.pt` sha `777f947b…`, `generic16k.pt` sha `c099052b…` | verified against `controller/data.json` |
| attention mass | `ds-r1a/kvhack/out/attn_kvzap_4k.pt` sha `cce0ab9c…`, `attn_kvzap_16k.pt` sha `22f6e178…` | `mass[l,h,t]`, mean over a query subset of the causal softmax weight, summed over the 4 query heads of a kv head (sums to 4.0 per head — checked) |

Command (12 s at 4k, 23 s at 16k, CPU on the 3060):

```
.venv/bin/python notes/r3c_probe.py --kv $KV/generic4k.pt  --attn …/attn_kvzap_4k.pt  --out notes/r3c_probe_4k.json
.venv/bin/python notes/r3c_probe.py --kv $KV/generic16k.pt --attn …/attn_kvzap_16k.pt --out notes/r3c_probe_16k.json
```

**Caveat, recorded rather than hidden:** r1a's prefill read repo markdown, `generic4k/16k.pt` is WikiText, so the
`(mass, energy)` pairing is across two texts of the same length. Both marginals are right; the joint is measured
under that mismatch. A mismatch can only *weaken* a correlation, so the drop-if below is conservative, and the
permutation control in §3 is what makes the gain trustworthy anyway.

## 1. Drop-if: correlation between attention mass and value energy

| | 4k | 16k |
|---|---|---|
| pooled Pearson on logs, V | −0.343 | −0.255 |
| pooled Spearman, V | −0.313 | −0.232 |
| **per (layer, head) Pearson median, V** | **0.011** | **−0.001** |
| per (layer, head) Pearson p10 … p90, V | −0.017 … 0.050 | −0.020 … 0.020 |
| per (layer, head) Pearson median, K | 0.015 | −0.007 |

**Not > 0.8, nowhere near it.** Inside a (layer, head) the attention a row gets and its value energy are independent
(corr ≈ 0). The pooled negative number is a *between-cell* effect: heads whose rows get more attention have smaller
values. That is exactly the premise of the brief — "being attended" and "having content" are different things — and
it is now measured rather than assumed.

## 2. Is there room? Flatness of the per-row energy

| | V (4k / 16k) | K (4k / 16k) |
|---|---|---|
| CV inside a (layer, head) | 0.461 / 0.456 | 0.160 / 0.147 |
| e / median, p5 … p95 | 0.44 … 2.13 / — | 0.76 … 1.33 / — |
| share of energy in the top 9.16% of rows | 19.6% / 19.2% | 12.4% / 12.1% |

V energy is a *mild* discriminator (2.1× the random share), K energy is nearly flat (1.35×) and cannot reorder
anything. This is the number that caps the axis: a second factor that spans only ~4× can only reorder rows whose
masses are within ~4× of each other.

## 3. The damage objective, at the codec's real operating point

At keep .12 the forced 128-row tail is paid first, so the free body budget is 2904 of 8×3964 rows per layer =
**9.16%**, and that is the fraction used here. Objective: `D = Σ_dropped mass·||v−mean||² / Σ mass·||v−mean||²`,
the share of the value-side output error a selector throws away.

| selector | D, 4k | D, 16k | dropped mass |
|---|---|---|---|
| attention mass only (= r3a) | 0.4444 | 0.2738 | 58.7% / 47.9% |
| **mass × value energy** | **0.3873** | **0.2420** | 61.5% / 50.6% |
| KVzap (the shipped selector) | 0.7434 | 0.7546 | 77.5% / — |
| value energy only | 0.7943 | 0.8112 | 91.0% / — |
| random | 0.8995 | 0.9052 | 91.1% / — |

Mixing is **−12.9% (4k) / −11.6% (16k)** relative to pure attention, at identical bytes. The (a, b) sweep is flat
along the ray a = b (only the ratio matters, as it must for a top-k): 4k best at a/b = 1 → 0.3873, a/b = 4 → 0.3981,
a/b = 1/2 → 0.4035. The K side is a different story: on the K objective attention is already best
(0.585 / 0.489) and mixing barely moves it (dropped K energy 90.8% → 90.6%), which is why the gain is smaller than
the V-side number suggests.

**Control (this is what makes the 12% real):** permute the energy inside each (layer, head), keeping both marginals
and destroying only the pairing. 8 seeds, 4k: mass×energy 0.4896, mass×energy^0.5 0.4591, pure attention 0.4444.
With the pairing destroyed, mixing is *worse* than pure attention. So the gain is a joint effect, not an artifact of
the energy marginal being heavy-tailed.

**The brief's premise, tested:** the rows attention keeps have mean energy 1.13–1.16× the median, but 7.0–7.3% of
them sit below *half* the median energy, and the p10 is 0.56×. So "attended but nearly empty" rows exist and are
about 7% of the kept set — enough to be worth 12% of the objective, not enough to be a different regime.

## 4. What this is worth in P, and why I will not quote a number

The controller's dev3 s16 curve (26 identical items) is 98.25 at keep .20 and 83.62 at keep .12 with KVzap. That
prices one unit of dropped mass-weighted value energy at 136 P, which would make mixing worth **+7.7 P** and
attention-only worth **+40 P** over KVzap at keep .12 — the second is impossible (P ≤ 100), so the linear model is
out of its range and I refuse to spend the first number as a claim. What survives is the ordering and the ratio:
mixing removes 11.6–12.9% less of the term that accounts for the whole .20→.12 gap, i.e. **+1 to +2 P**, and the
flatness in §2 is a hard ceiling: even a *perfect* energy-aware reordering cannot do better than the a = b ranking,
so this axis cannot be worth much more than that at keep .12.

## 5. The candidate

`solutions/v13.py` = `solutions/v10.py` + `KVH_SEL={kvzap,attn,mix}` and `KVH_SEL_AB="a,b"` (and `KVH_ATTNQ`,
default 256 queries). `attn` and `mix` measure both terms from tensors the prefill already produces
(`observe_prefill` gets full q, k, v), so **the score costs zero bytes in the archive**: same keep, same ratio,
different rows. Cost is compute inside `compress()`: at 16k with 256 queries it is ~2–3 s per item on an H200
(chunked logits, 64 MiB per block), which is the only reason it is not free.

Smoke test on CPU (synthetic 2-layer assets, `model=None`): mass sums to 4.0 per head, `attn` reproduces
`log(mass)` exactly, `mix` reorders all rows, `_select` still forces the tail and returns a valid mask.

Interface change needed for packing: `tools/pack_v10.py` reads `solutions/v10.py` by name, so packing v13 needs a
`--source` argument (one line, `open(a.source)`); I did not make it because I spent the round's time on the
measurement, not on a pack the controller can do in a minute.

## 6. What the controller should run (one job, two arms)

The eval cost is the reason there is no P here: 26 s16 items are 321 s of item time, so two arms at 26 items is
10.7 min plus two model loads — over the 12-min cap, and one arm alone cannot separate mixing from the
attention-scoring change it sits on top of. The sensitive instrument for a +1–2 P effect is not 26 binary scores but
the paired next-token KL against identity on the same contexts (`tools/sens.py --cont 128` style, no answers read):
~1 min per arm. Arms, in this order:

```
KVH_SEL=attn KVH_KEEP=0.12 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_TAILSTEP=0.5   # r3a's arm, the baseline here
KVH_SEL=mix  KVH_SEL_AB=1,1 KVH_KEEP=0.12 …                                # this axis
```

If a P number is wanted instead, the honest pair is `--per-task 1` (13 items, 13 tasks) × 2 arms = ~5.5 min of item
time in one 12-min job, reported as a paired per-item difference, not as a P.
