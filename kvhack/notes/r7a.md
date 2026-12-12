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
