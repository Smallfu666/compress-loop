# r7a — "few rows x many bits" vs "many rows x few bits" at matched payload: the equal-rate A/B/C

Status: preregistered before the GPU run. Arms packed, CPU gate passed, one job on the s16 slice.

## The question

A public participant (ilsao) reports **5 % of positions per head, K channels BF16/INT4/INT2 = 0/16/112, V all INT2,
DEFLATE -> 127.33x / P 95.02** (their local LongBench100, not an official score). They keep less than half the rows we
keep and spend roughly twice the bits per value, and their ratio is higher. That is a different operating point on the
same trade-off curve: **rows kept vs bits per kept value at a fixed archive size**.

This round holds the archive size fixed and moves along that curve. Three arms, one codec, one selector, one job:

| arm | keep | K step | V step | why |
|---|---|---|---|---|
| A (control) | .12 | 1.6 | 1.5 | the shipped keep-.12 point (r3a control, 101.96x on the 26-item slice) |
| B | .06 | 0.61 | 0.57 | half the rows, twice the bits |
| C | .08 | 0.95 | 0.91 | two thirds of the rows, 1.5x the bits |

Every arm: `KVH_NORM_K=row`, `KVH_TAILSTEP=0.5`, `--unit head --fit all`, KVzap selector, `solutions/v10.py`, packed by
`tools/pack_v10.py`. Only (keep, step) differs.

## CPU gate: the brief's steps point the wrong way, and the fix lands the three arms within 0.02 %

The brief proposed B = keep .06 with steps K 3.2 / V 3.0 ("twice as coarse") expecting ~100x. Coarser steps *save*
bytes, so halving the rows and doubling the step cannot hold the ratio: it multiplies it by ~3.7. Measured on the
public 16k capture (`notes/r7a_cpu.py`, real codec, shipped KVzap scores, exact `torch.save` size):

| arm | keep | step | kept_frac | bits / coded value | archive bytes | ratio | rel_k | rel_v |
|---|---|---|---|---|---|---|---|---|
| A | .12 | 1.6 / 1.5 | .1202 | 1.230 | 22 328 329 | **108.20** | .0547 | .1573 |
| brief B | .06 | 3.2 / 3.0 | .0602 | 0.670 | 6 091 721 | 396.59 | .1269 | .4123 |
| B | .06 | 0.61 / 0.57 | .0602 | 2.455 | 22 329 353 | **108.19** | .0104 | .0221 |
| C | .08 | 0.95 / 0.91 | .0802 | 1.843 | 22 324 489 | **108.22** | .0231 | .0588 |

So the brief's B is 3.7x off, and the equal-ratio version needs steps **four times finer**, not two times coarser:
holding the archive size while halving the rows means 2.455 bits per kept value instead of 1.230. The gate the brief
asked for ("within 10 %, else adjust the step") is what produced this; the adjusted arms agree to **0.02 %** in bytes,
which is what makes the P comparison a clean equal-rate one.

Two facts already visible before any GPU time:

* the fixed overhead (row mask 589 824 B + per-head mean/scale 148 608 B + 4 sinks 146 753 B = 885 kB, 4 % of the
  archive) does not shrink with keep, so halving keep does not halve the archive;
* at matched bytes, B's kept rows are **7.1x** more accurate than A's in V (.0221 vs .1573) and **5.2x** in K, while
  A keeps 2x as many rows. That is the trade the arms price.

Packed artifacts (all three round-trip on the real 16k capture, all finite, 36 layers, bytes reproduce the table):

| arm | compress.py sha256 | assets.pt sha256 |
|---|---|---|
| A | `44817fae8afea45538c0c7f2337144412521ac4eabe61b6c60321a769a7d2f4a` | `3164217bd61745a264b4fbf2ec7f3154cc777c75942e2a3eb6fe7751845dca24` |
| B | `9a59cf8fae24883da1cd6e00c2027fe8e8c194a9e1d3db437fc9d0c4e0b5ccc9` | same (one assets.pt for all arms) |
| C | `578a2dbefd04a4399fb83f23073a95185e04533250ec1b47ef3917831b3fa425` | same |

## Eval design

* Slice: RULER 16384, `--skip 2 --per-task 1` = **13 items, one per task**, all 13 RULER tasks. Chosen because the
  cached identity baseline `$KVH_STORE/base/<rev8>/r16.jsonl` already covers these item ids and item hashes
  (it is the 26-item `--skip 2 --per-task 2` run), so the denominator is measured, not derived.
  Baseline score sum over these 13 items: **11.50** (12 items at 1.0, `vt` at 0.5, `qa_1` at 0.0).
* All three arms in **one job**, same GPU, same image, same model revision, arm order A, B, C so that a job cut short
  still leaves the primary comparison (B vs A) complete. Per-item jsonl is flushed per item.
* Resolution: 1.0 of score = 8.70 P on this slice; the smallest score step the tasks produce is 0.25 = 2.2 P.
  **13 items cannot resolve 2 P as such** — it can resolve it only as a single 0.25 score step, so the decision
  below is stated on the paired per-item direction as well as on the aggregate.
* Not measured here: keep .05, and any selector change. If an arm wins, the next step is a 26-item confirmation of
  A vs that arm, not a new axis.

## Decision rule (fixed before the run)

* **Direction confirmed** if B or C is **>= 2.0 P above A** (aggregate) — and then the item direction should agree
  (more items better than worse). That would be the first 100x candidate this codec has produced, and the next push
  is keep .05 with the step solved the same way.
* **Axis dead** if **B and C are both >= 2.0 P below A**. Then "few rows x many bits" does not hold on our codec, and
  the reason is the one r6b already priced: at keep .12 the kept rows carry only 1.1-1.6 % of the total squared error,
  so a 7x better kept-row error can buy at most ~1 % of distortion while halving the rows doubles the evicted share.
* Anything in between (-2 .. +2) is reported as inconclusive and goes to a 26-item confirmation of the best arm
  against A, not to a claim.
* Prior evidence this rule is set against: r3b measured keep .10 at the *same* steps as A and got **-7.2 P** at
  123.37x (26 items, same slice family). If the bits bought at equal bytes are worth less than those 2 points of keep,
  B and C land below that line.

## Ceiling

Matched bytes, so the ratio is not the prize; the prize is P at 108x payload-equal (about 102x on the dev slice once
the item's own mask and length are counted). The ceiling of the axis is B's kept-row accuracy bought at A's row count,
which no arm here tests: B at keep .12 with steps 0.61/0.57 would be 2.1x the archive (about 51x) — that is the
"many rows x many bits" corner and it is not a 100x candidate. So this round can only confirm or kill the direction;
it cannot produce a 100x submission on its own unless an arm clears P 95, in which case 108x at P >= 95 is
submittable as-is.

## Commands

```
KVH_CAPTURED=$KVH_CAPTURED .venv/bin/python kvhack/notes/r7a_cpu.py --keep 0.12 --stepk 1.6 --stepv 1.5 \
    --keep 0.06 --stepk 0.61 --stepv 0.57 --keep 0.08 --stepk 0.95 --stepv 0.91 --out /tmp/r7a_arms.json
# GPU (one job, 15-minute cap, three arms):
dsrun r7a --time 00:15:00 -- bash kvhack/notes/r7a_eval.sh
```

The brief asked for `--time 00:20:00`; `dsrun` refuses anything over 15 minutes (K2 section 2) and does not shorten
it, so the job is 15 minutes and the arms are ordered to survive a cut.

---

# RESULT — the axis is dead, by 7.8x and 6.3x its own threshold

One job (`1019808`, 5:52 elapsed, one H200, torch 2.14.1+cu130 / transformers 5.19.0, dsrun session `r7a`,
6 GPU-minutes of the 60-minute cap). 13 items, one per RULER task, `--skip 2 --per-task 1`, baseline
`r16.jsonl` (base score sum 11.50 over these 13 items).

| arm | keep | K/V step | kept_frac | P | ratio | max_t |
|---|---|---|---|---|---|---|
| **A** (control) | .12 | 1.6 / 1.5 | .1202 | **93.04** | 102.06x | 10.8 s |
| **B** | .06 | 0.61 / 0.57 | .0602 | **77.39** | 105.25x | 11.3 s |
| **C** | .08 | 0.95 / 0.91 | .0802 | **80.43** | 104.36x | 10.2 s |

Paired on the same 13 items (1.0 of score = 8.70 P):

| comparison | delta P | items better | worse | equal | sign test, one-sided |
|---|---|---|---|---|---|
| B − A | **−15.65** | 0 | 4 | 9 | p = .0625 |
| C − A | **−12.61** | 0 | 3 | 10 | p = .125 |
| C − B | +3.04 | 2 | 1 | 10 | — |

**Drop-if FIRED.** Both arms are far below A: −15.65 and −12.61 P against a 2.0 P threshold. It is not a
noise reading: the resolution of this slice is 0.25 score = 2.2 P, so the losses are 7x and 6x one resolution step,
and **neither arm is better than A on a single one of the 13 items**. The two arms also landed at a *better* ratio
than A (105.25x and 104.36x vs 102.06x), so the loss is not bought back in rate — at equal-or-better bytes, half the
rows with twice the bits is 15.65 P worse.

Per-item, the whole difference is 7 items (the other 6 score identically in all three arms):

| item | base | A | B | C |
|---|---|---|---|---|
| 16384-cwe-2 | 0.50 | **0.70** | 0.40 | 0.50 |
| 16384-niah_multiquery-2 | 1.00 | 1.00 | 0.75 | 0.75 |
| 16384-niah_multivalue-2 | 1.00 | 1.00 | 0.75 | 1.00 |
| 16384-qa_2-2 | 0.00 | **1.00** | 0.00 | 0.00 |
| 16384-niah_multikey_1-2 | 1.00 | 0.00 | 0.00 | 0.00 |
| 16384-qa_1-2 | 1.00 | 0.00 | 0.00 | 0.00 |
| others (6) | — | equal | equal | equal |

(`niah_multikey_1` and `qa_1` fail for the control too: they are the codec's known keep-.12 weakness, not this axis.)

## What the exchange rate is

At this operating point a kept row and a bit cost the same thing in archive bytes: halving keep multiplies the payload
by 0.5, doubling bits/value multiplies it by 2. B spends exactly that trade — keep .1202 → .0602 and 1.230 →
2.455 bits per kept value, archive equal to 0.005 %. The measured exchange rate is **rows beat bits by 15.65 P**, and
C (two thirds of the rows, 1.5x the bits) says the same at −12.61 P. The marginal row is worth roughly 3x the marginal
bit here.

Three independent measurements now agree, which is why this is a dead axis and not a bad slice:

1. this run: −12.6 / −15.7 P at matched bytes, 0/13 items better;
2. r3b: keep .10 at A's *own* steps, 26 items, −7.2 P at 123.37x — rows alone, no bit compensation;
3. r6b: at keep .12 the kept rows carry only 1.13-1.63 % of the total squared error, so making them 5-7x better can
   buy at most ~1 % of distortion, while halving the rows doubles the evicted share. The bits were never worth 15 P.

## Why the public 5 %-keep result does not contradict this

ilsao's 127.33x / P 95.02 keeps 5 % of positions with ~2.1-2.25 bits per value — B is that operating point
(6 %, 2.455 bits, 105x) and scores **77.4** on this slice. The 17.6 P gap is therefore not explained by the rows/bits
trade; it is in the selector, the reconstruction, or the benchmark. Two facts point at the benchmark: ilsao's number is
LongBench100 under their own local protocol (the recon file itself labels it "not a validated official competition
submission"), and their own matched control says **bits are worth +0.43 P with a [-1.87, +2.73] interval** — the same
"bits buy nothing" result this round measured, from the other direction. So their advantage lives somewhere this axis
does not touch, and 5 % keep is not transferable to our codec on our slice.

## What this leaves

* "few rows x many bits" at equal bytes: **closed**. Do not re-open with a different selector — the row/bit exchange
  rate is a property of the codec's distortion budget, not of which rows are chosen.
* The other corner, "many rows x many bits" (keep .12 at 0.61/0.57), is 2.1x the archive = **~51x**: real but not a
  100x candidate, and it is the r3b/r6b family that is already priced.
* The only lever this round leaves standing for 100x+ is the one every dead axis has pointed at: at keep .12 the
  evicted 88 % of rows carry ~98 % of the distortion, so P at 100x needs the *evicted* rows reconstructed, not the
  kept rows refined (K0's open item 4, zero-bit decoder-side reconstruction).
