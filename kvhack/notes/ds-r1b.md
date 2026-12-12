# ds-r1b — cheap protection for the dropped rows (axis #2): measured, and dominated

Round 1, 2026-12-12. Branch `search/ds-r1b`. One axis: spend ≤15 % of the bytes that keep .20 → .12 saves
on a *cheap* representation of the rows the codec throws away. No GPU spent (see §5).

## 1. Ceiling and drop-if, written before the measurement

- **Ceiling.** Dropped rows made free would give P at keep .12 the P of keep .20 (89.88 on the controller's
  RULER dev2 16k / 26 items) while keeping ~104×. The patch is worth something only if it closes the 2.69-point
  gap at a byte cost small enough to stay above 64.11× (keep .20's ratio) — i.e. **the patch has to be cheaper
  per unit of recovered error than simply keeping the row**.
- **Drop-if.** (a) the best representation inside the 15 % budget removes < 20 % of the dropped rows'
  squared error, or (b) at equal bytes the patch is not better than raising keep. Written before the run.

## 2. What was measured (CPU only)

`kvhack/tools/dsr1b_rd.py` rebuilds the codec's own coordinates for `captured/generic4k.pt` with the fitted
per-head KLT (`klt_v1.pt:head_all`, re-orthonormalised as v10 does): K de-RoPE'd, per-head mean removed,
per-head scale, `y = x · B`. The keep mask is v10's (4 sink + 128 tail forced, one global budget); KVzap's
score is replaced by a row-norm proxy, with a random-drop control (§4). The kept rows go through v10's actual
quantiser (uniform step 1.0 / 1.5, columns below the group cutoff dropped) so the reference error is the
codec's own. Reproducing the fitted per-column variance to three decimals (top1/top4/top8 = .739/.825/.856
measured against .731/.823/.855 fitted) shows the coordinates are the codec's.

```
uv run --frozen python kvhack/tools/dsr1b_rd.py \
  --kv "$KV/generic4k.pt" --klt "$KV/klt_v1.pt" \
  --keep 0.12 --out /tmp/dsr1b/k0.12norm.json
```

`KV` is the shared read-only capture area (`captured/` in the controller's `data.json`).

keep .12: 2 074 176 dropped rows, 282 816 kept rows, 36 layers × 2 kinds. Error reduction is
`1 − ‖x − x̂‖² / ‖x‖²` over the dropped rows only, in normalised coordinates; `%` is that fraction.
The codec's own quantiser leaves **14.69 % (K) / 10.17 % (V)** relative squared error on the rows it *does* keep.

### The four representations the brief asked for, at keep .12

| representation | B/row | K err ↓ | V err ↓ | cost at keep .12 | ratio |
|---|---|---|---|---|---|
| whole-layer shared fill (0 bits, dropped-rows mean) | 0 | 0.05 % | 0.02 % | 0 | 104.4× |
| layer-shared rank-4 (4 sign bits, ideal magnitudes) = m4b1 | 0.50 | 2.83 % | 1.94 % | 1.04 MB | 88.5× |
| 4-bit scalar on the layer-mean direction | 0.50 | 2.02 % | 1.10 % | 1.04 MB | 88.5× |
| top-4 principal directions × 4 bit | 2.00 | 4.62 % | 3.12 % | 4.15 MB | 60.8× |
| top-8 × 3 bit | 3.00 | 9.69 % | 6.03 % | 6.22 MB | 50.3× |
| **top-8 × 2 bit (best at 2 B)** | 2.00 | **8.75 %** | **5.47 %** | 4.15 MB | 60.8× |

Full sweep (`m` coefficients × `b` bits each, Lloyd-Max on each coefficient's own spread):

| m×b | B/row | K | V | mean %/B |
|---|---|---|---|---|
| 1×1 | 0.125 | 0.59 | 0.48 | 4.3 |
| 2×1 | 0.250 | 1.28 | 0.97 | 4.5 |
| 4×1 | 0.500 | 2.83 | 1.94 | 4.8 |
| 4×2 | 1.000 | 4.06 | 2.75 | 3.4 |
| 4×4 | 2.000 | 4.62 | 3.12 | 1.9 |
| 8×2 | 2.000 | 8.75 | 5.47 | 3.6 |
| 8×3 | 3.000 | 9.69 | 6.03 | 2.6 |
| 16×2 | 4.000 | 14.86 | 10.93 | 3.2 |
| 32×1 | 4.000 | 17.39 | 15.41 | 4.1 |
| 16×4 | 8.000 | 16.92 | 12.40 | 1.8 |

Two facts fall out of the sweep and they are the round's product.

**Fact 1 — the dropped rows are isotropic in the codec's basis.** The ideal top-m energy fraction of the
dropped rows is 1.0 / 2.1 / 4.7 / 10.1 / 17.1 / 28.5 % at m = 1 / 2 / 4 / 8 / 16 / 32 for K, and
0.8 / 1.6 / 3.2 / 6.3 / 12.5 / 25.0 % for V — V is exactly m/128. The *kept* rows in the same basis hold
28.0 % (K) / 25.1 % (V) in the top 32, and the fitted all-rows spectrum reaches 92 % at layer 0 K. So the
low-rank structure that makes the codec work lives entirely in the rows the codec keeps; the discarded rows
are white noise. That is why 4 × 4 bit (4.6 %) is worse than 8 × 2 bit (8.75 %) at the same 2 B: the value
is in *how many* coordinates you touch, never in which ones, and 4-bit magnitudes buy nothing on a Gaussian
coordinate.

**Fact 2 — no cheap representation is cheaper per unit of error than the codec's own quantiser.** The
frontier is ≈ **0.23 B per 1 % of a dropped row's squared error** (4.8 %/B at best, m4b1). A fully coded row
costs 128 × 1.5 bit = 24 B and removes ~90 % of its error = **0.27 B per 1 %**. The patch is at most 1.2×
more efficient than keeping the row, and it buys that margin on the rows the score cares about *least*
(low norm, lowest KVzap score). A 1.2× efficiency edge cannot survive the mask difference: a kept row is
exact in the attention structure, a patched row is approximate in it.

## 3. The arithmetic against the controller's numbers

4k item: 603 979 776 original bytes. keep .12 at 104.41× → archive 5.78 MB; 15 % of it = **0.42 B/row**.
The nearest measured points are 0.25 B (1.28 % / 0.97 %) and 0.50 B (2.83 % / 1.94 %), so the budget buys
**≈2 % of the dropped rows' squared error**. The controller's suggested 2 B/row is 4.15 MB = **72 % of the
whole archive**, taking 104.41× → 60.8× — below keep .20's 64.11×.

Error-equivalence with keep .20 (total relative squared error = (1−k) + k·e_kept, e_kept measured above):
keep .12 = .898 (K) / .892 (V), keep .20 = .831 / .822, so the patch must remove **7.6 % (K) / 8.0 % (V)** of
the dropped rows' error. The best 2 B representation (8×2) gives 8.75 % / 5.47 %: it clears the K bar, misses
the V one, and costs 72 % more bytes than keep .12 and 5.4 % more than keep .20 — for at best keep .20's
quality. **It is dominated by simply raising keep**: same P, 60.8× instead of 64.11×. At the 15 % budget it
buys ~2 % of the error and cannot move 2.69 points of P.

## 4. Controls

- Random drop instead of the norm proxy (keep .10, 2 121 264 rows): every number moves by < 2 % relative
  (8×2: 8.65 % / 5.39 % against 8.75 % / 5.47 %; 4×4: 4.58 / 3.10 against 4.62 / 3.12). keep .20 gives the
  same table as keep .12. So the isotropy is a property of the per-head-normalised KLT coordinates, not of
  which rows KVzap happens to discard — the conclusion does not rest on the proxy.
- The kept-row reference error (14.7 % / 10.2 % at steps 1.0/1.5) reproduces the handover's 4× step scaling
  from 0.027 (V, step 0.7) → 0.108 (V, step 1.5), which is what a faithful rebuild should give.

## 5. Why no GPU was spent

The skill says do not pay for a level the cheaper one killed. The CPU table says the best representation at
any affordable budget is dominated by raising keep, so a P measurement can only confirm 60.8× at 89.9 P —
a candidate that is strictly worse than what we already have. No `dsrun`, no `./x gpu`.

## 6. What would change the answer

1. **A metric where a dropped row's *attention mass* matters more than its norm.** Everything above is
   energy; if P is driven by softmax mass, the right patch is not a reconstruction but a per-row attention
   correction (0 bits, decoder-side), which is axis #4, not this one.
2. **A basis fitted on the dropped rows.** Their covariance is isotropic in the kept-rows basis by
   construction; if a basis fitted on *them* has a steep spectrum, the 0.23 B/% constant falls. Cheap to
   test (one covariance per layer on the dropped rows) and it is the only version of this axis that is not
   already excluded by the numbers above.
3. **Per-layer keep instead of one global budget** (axis #3). The isotropy result says the dropped rows carry
   no shared structure, so moving rows between layers cannot be worse than coding them cheaply — but that is
   a different axis.

## 7. Verdict

**Drop.** The 15 % budget buys ~2 % of the dropped rows' error; the best representation at 2 B/row reaches
keep .20's error-equivalence at 60.8× and is dominated by keep .20 at 64.11×; and the reason is structural —
the discarded rows are isotropic in the codec's basis, so their error can only be bought coordinate by
coordinate at essentially the price of coding them properly.
