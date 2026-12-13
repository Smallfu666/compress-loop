# r9a — the rate-quality curve at fixed keep .12: how far can the step go?

Status: preregistered **before** the GPU run. CPU gate passed, three arms packed, one job on the same 13-item slice
as r7a so the control is a known number (93.04).

## The question

Every step question this team has priced so far was priced *at keep .20* (663 -> 574: K1.6/V1.5 -> K2.0/V2.0 costs
6.3 P for +27% ratio) or *in the other direction* (r7a: at matched bytes, halving the rows and doubling the bits costs
15.7 P). The one direction nobody has measured is **keep fixed, steps coarser**: spend the bytes saved on nothing,
just take the ratio.

That is a legitimate candidate because the two priors that bracket it disagree by 20x:

| prior | what it says for C |
|---|---|
| r6b's distortion accounting: at keep .12 the kept rows carry 1.13-1.63% of total squared error, so doubling their error moves total distortion by +2.1% -> at r6b's own 16.7-33.6 P/unit calibration, **-0.3 to -0.6 P** | C ~ 92.4-92.7 |
| the official 663-vs-574 pair: the same coarsening at keep .20 cost 6.3 P for a +1.85% distortion move, i.e. ~340 P/unit, **-7.1 P** | C ~ 86 |

Both are arithmetic on measured numbers; they cannot both be right about how P responds to kept-row error. One job
decides, and the answer also prices every future step change.

## Arms (only the two steps differ; keep .12, row-norm K, tailstep .5, KVzap selector, unit head / fit all)

| arm | K / V step | intent |
|---|---|---|
| **A** (control) | 1.6 / 1.5 | the shipped keep-.12 point, 102.06x / P 93.04 on this slice (r7a) |
| **B** | 2.0 / 1.9 | +25% step, the 574 coarsening applied at keep .12 |
| **C** | 2.4 / 2.3 | +50% step, the #2 leaderboard's 0.86 bits/kept-value point |

## CPU gate — the three arms land where the brief said they would (within 6.5%)

`notes/r7a_cpu.py` (the real codec, unmodified) on the public 16k capture, shipped KVzap scores, exact `torch.save`
bytes; then the same at 4k, then each **packed** `compress.py` loaded by path and round-tripped:

| arm | archive bytes @16k | ratio @16k | bits / kept value | brief expected | rel_k | rel_v |
|---|---|---|---|---|---|---|
| A | 22 328 329 | 108.20 | 1.230 | 1.23 | .0547 | .1573 |
| B | 18 046 345 | 133.87 | 0.994 | ~1.0 | .0753 | .2341 |
| C | 14 759 497 | 163.69 | 0.813 | ~0.86 | .0970 | .3135 |

* The 16k capture ratio is not the dev ratio: r7a's A measured 108.20 here and **102.06** on the 13 dev items
  (the item's own mask codes slightly more per row). Carrying that factor (.9433) forward: **B ~ 126.3x, C ~ 154.4x**.
* Gate verdict: B is +1.0% on its 125x target, C is +6.5% on its 145x target. Both inside the brief's 10% band, so
  the steps were not adjusted. C's predicted dev ratio is 154.4x, i.e. the same archive size as the #2 leaderboard
  entry (154.35x), which is the comparison this round exists to make.
* Fixed overhead is 885 185 B at 16k = 4.0% of A's archive but 6.0% of C's; it does not scale with keep or step, so
  the curve flattens: A->B buys 24% ratio, B->C only 22%.
* Round-trip of the packed files: bytes identical to the gate to the byte (6 542 921 / 5 437 129 / 4 583 881 at 4k),
  36 layers, finite, kept_frac .1209 for all three. A's packed `compress.py` sha256 is
  `44817fae…7d2f4a`, byte-identical to r7a's control, so the control arm is the same artifact that measured 93.04.
* Distortion move A->B->C (v10's own kept-row relative error, squared): V .1573 -> .2341 -> .3135, K .0547 -> .0753
  -> .0970. On the (1-keep) + keep*rel model that is +1.0% / +2.1% of total V distortion.

## Decision rule (fixed before the run)

* **Axis dead** if C is **>= 10 P below A** (the brief's drop-if). Coarse quantisation at keep .12 would be
  unaffordable, and 154x would have to come from structure we do not have.
* **New candidate** if **C >= 92 P**. At a predicted 154.4x that is the #2 leaderboard point with our codec, and it
  becomes the parent for the next round regardless of what happens to the B arm.
* **Curve measured, no candidate** if C lands in [A-10, 92). Then the honest reading is the slope, in P per 10% ratio,
  and the next round should buy ratio somewhere else.
* The intermediate arm B is the one that separates the two priors: if B ≈ A-0.5 the accounting model holds and C is
  ~92; if B ≈ A-5 the 574-style steep response holds and C is ~86.

## Commands

```
# CPU gate (both captures + packed round-trip), ~2 min on 2 threads
.venv/bin/python kvhack/notes/r7a_cpu.py --kv $KV/generic16k.pt --scores kvhack/out/attn_kvzap_16k.pt \
    --keep 0.12 --stepk 1.6 --stepv 1.5 --keep 0.12 --stepk 2.0 --stepv 1.9 \
    --keep 0.12 --stepk 2.4 --stepv 2.3 --out kvhack/out/r9a_cpu16k.json
# GPU (one job, 15-minute cap, three arms, A first):
dsrun r9a --time 00:15:00 -- bash kvhack/notes/r9a_eval.sh
```

---

# RESULT — the curve is measured: the first 22% of ratio is free, the next 21% costs 3 P

One job (`dsrun r9a`, 6 GPU-minutes of the 60-minute cap, elapsed 5:28, one H200, torch 2.14.1+cu130 /
transformers 5.19.0). Same 13 items, same identity baseline (`base_sum` 11.50), same image as r7a. **A reproduced
r7a's control to the digit (93.04 / 102.06x)**, so the comparison is against a measured control, not a re-derived one.

| arm | K/V step | kept | bits / kept value | ratio | P | dP vs A |
|---|---|---|---|---|---|---|
| A (control) | 1.6 / 1.5 | .1202 | 1.345 | 102.06x | **93.04** | — |
| B | 2.0 / 1.9 | .1202 | 1.100 | **124.81x** | **92.17** | **-0.87** |
| C | 2.4 / 2.3 | .1202 | 0.908 | **151.07x** | **89.13** | **-3.91** |

Paired per item (1.0 of score = 8.70 P, smallest task step 0.25 = 2.2 P):

| comparison | dP | better | worse | equal | sign test one-sided |
|---|---|---|---|---|---|
| B - A | -0.87 | 1 | 2 | 10 | p = .50 |
| C - A | -3.91 | 1 | 3 | 9 | p = .31 |
| C - B | -3.04 | 2 | 2 | 9 | p = .69 |

## What the curve says

* **B is free.** +22.3% ratio for -0.87 P, which is 0.4 of one resolution step and a net-wash item pattern
  (+1 `niah_multikey_1`, -1 `qa_2`, -0.10 on `cwe`). 124.81x / P 92.17 is the best rate this codec has ever reached
  at this quality.
* **C is not free.** +21.0% more ratio costs -3.04 P, 3.5x the price of the first increment, and the item direction
  agrees (1 better, 3 worse). The curve is convex: 0.39 P per 10% ratio from A to B, 1.45 P per 10% from B to C.
* **Drop-if did not fire** (C is -3.91 P, not -10) and **the ceiling did not fire either** (C is 89.13, not >= 92).
  Coarse quantisation at keep .12 is affordable; it is just not affordable *enough* to reach the gate on its own.
* The two priors bracket the answer and both were wrong in an informative way: r6b's distortion accounting predicted
  -0.3 to -0.6 P (measured -3.91, so P responds ~7-10x more steeply than 16.7-33.6 P/unit), and the 663-vs-574 pair
  predicted -7.1 P (so the response at keep .12 is shallower than the keep-.20 pair implied). The step response is
  superlinear in the step, not in the keep.

## The comparison this round existed to make

At the same ~124x, **buying ratio with the step instead of with keep is worth ~6-7 P**:

| point | ratio | P | slice |
|---|---|---|---|
| keep .10, 1.6/1.5 (r3b) | 123.37x | 84.93 | 26 items s16, control 92.14 |
| keep .12, 2.0/1.9 (r9a B) | 124.81x | 92.17 | 13 items s16, control 93.04 |

And the leaderboard comparison the brief asked for: our C sits at **151.07x / P 89.13** against the #2 entry's
154.35x / P 98.92 — a **9.8 P gap at essentially the same archive size**. So 154x is *nearly* reachable with a step
change alone (3.9 P, not 10), but the 9.8 P that #2 has at that rate is structure we do not have: no step policy
closes it, because our own step curve says the ratio at 151x already costs everything it can.
