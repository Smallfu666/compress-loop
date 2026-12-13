# r5a — a static per-(layer, head) keep table, solved by water-filling on KVzap coverage

Axis (K0 open item #3, the sizing half): the codec spends ONE keep fraction on the whole model. Replace it with a
fixed table of 288 fractions, one per (layer, head) cell, solved **offline** on public generic KV so that every
cell's mass coverage is as equal as the same total budget allows. No new representation, no new coder, no extra
bytes: `.py` is not in the ratio denominator and the table is baked into `compress.py`.

## What the codec actually does (this is not uniform, and the brief's premise is wrong)

`_select` with `--unit head` takes **one global top-K on the raw KVzap score** over all 288 cells. Nothing forces
a cell to get .12. On `attn_kvzap_16k.pt` (`notes/r5a_cpu.py`, 1.6 s CPU):

| allocation (same total budget) | per-cell keep min / median / max | mass coverage min / median / mean | total coverage |
|---|---|---|---|
| uniform .11307 per cell (the brief's picture) | .113 / .113 / .113 | .0403 / .2216 / .2746 | **79.09** |
| **control** — global top-K, the shipped rule | **0.000 / .0104 / .9811** | **0.000 / .0270 / .1400** | **40.33** |
| **max-min water-filling (the axis)** | **.005 / .1050 / .4425** | **.1974 / .2120 / .2483** | **71.50** |
| greedy marginal coverage (bonus arm, same signal) | .010 / .0900 / .3825 | .0059 / .2557 / .2830 | 81.51 |

So: the shipped rule keeps a median of **1.0 %** of a cell and gives up to 98 % to a few cells; 196 of 288 cells
are starved below half the fair share. Water-filling lifts the worst cell's coverage **0.0403 → 0.2099 (5.2×,
r4a's number reproduced)** with the mean keep fixed at .11307, at a cost of 88.5× spread between the richest and
poorest cell. The brief's kill switch ("table within 2× of uniform → dead") does **not** fire.

## The problem with the objective, stated before the eval

The control keeps **40.3** units of mass coverage and reads **P 92.14** (r3a, same 26 items). The uniform per-cell
allocation keeps **79.1** — twice as much — and r3a's sibling experiment (r2a: per-head z-scored KVzap, equal
per-head budget) reads **47.67**. r3a's own dead axis is the extreme case: attention-mass ranking keeps **0.599**
of the mass and reads **19.21**. In this codec, more retained mass has meant *worse* P, twice, by 45 and 73 points.

Water-filling optimises exactly that statistic. What it really does here is take budget away from the 90-odd cells
where KVzap's ranking is nearly exhaustive (coverage .5–.88 at keep .12) and hand it to the cells where KVzap is
close to random (coverage .04), so those cells can buy mass with *rows KVzap thinks are unimportant*. Spearman
between the water-filled table and the control's own effective keep is only **+0.473**; between the table and
uniform-cell coverage it is **−0.979** (i.e. it is the anti-uniform, as designed).

Prediction, written before the run: **mm ≤ uni < kvzap**, mm most likely in the 20–55 P band, and the useful
deliverable is the *link* test — if 5.2× floor lift buys nothing while 2× mean-coverage lift costs 45 points, then
coverage is not a sizing objective at all and K0 item #3's sizing half closes negative.

## Design of the one GPU job (3 arms, one codec, one asset file, one item set)

`out/r5a_{kvzap,uni,mm}/compress.py`, all from `solutions/v15.py` (= v10 + `KVH_KEEPC`), all
`KVH_KEEP=0.12 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_NORM_K=row`, assets sha `3164217b…` (r3a's file, so the basis is
identical and the only difference is the keep mask). Predicted rows at n=16384: 566 093 / 566 208 / 566 067
(spread 0.025 %, i.e. byte-neutral). `uni` isolates "no competition", `mm` isolates "the water-filled table".

CPU guard (`notes/r5a_guard.py`, 12 s): every arm round-trips a fake 36×8×1600 cache with finite values, every
head's mask is a prefix carrying the 4 sinks and the 128-row tail, each cell's kept count equals
`ntail + round(f_cell × free)` of the baked table to the row, and the row sets differ (Jaccard control↔mm 0.397,
uni↔mm 0.742).

## Drop-if (fixed now)

P(mm) − P(kvzap control) < +1.0 on the same 26 items at the same kept fraction → the static per-cell table is dead.
Secondary, and it is the one I actually expect to fire: P(uni) < P(kvzap) − 5, which would say the *competition*
is the load-bearing part and no per-cell budget can be sized from this signal.

## Files

- `notes/r5a_cpu.py` → `out/r5a_alloc.json` (allocation tables + coverage statistics; input `attn_kvzap_16k.pt`)
- `notes/r5a_guard.py` → `out/r5a_guard.json`
- `notes/r5a_eval.sh` (3 arms concurrently, 700 s budget)
- `solutions/v15.py` (v10 + `KVH_KEEPC`, 288 fractions of the free-competition body, layer-major then head)

## GPU status: the job never got an interpreter (5 launches, rc 6, nothing measured)

`dsrun r5a --time 00:15:00 -- bash kvhack/notes/r5a_eval.sh` was submitted five times between 14:31 and 14:36 and
every one landed on **`the same H200 node`**, where no python has `torch` (`python3.9`, the system `python`, and
`~/.conda/envs/gpu-byteplane-scan` all raise `ModuleNotFoundError: torch`; `/opt` carries no sglang image, so the
script's `/opt/*/lib/python3*/site-packages` fallback has nothing to add).  r3a hit the same node once and a retry
landed elsewhere; the scheduler gave me the same node five times in a row, so retrying is not a strategy here.
`/opt/offline-repo` is an RPM repo (no torch wheels), and there is no venv on `/work` (r4c's `r4c-py` is only the
`--target` pyarrow dir, not an interpreter).

Ledger: 5 minutes of the 60-minute session cap, all of it launch overhead; **no eval data was produced**.

To finish it on a node that has the image, nothing needs rebuilding — the commit is complete and the script packs
its own arms:

```bash
ssh nano4 "cd /work/\$USER/ds/r1c && git fetch -q origin search/ds-r1c && git checkout -q FETCH_HEAD && \
  /work/\$USER/ds/bin/dsrun r5a --time 00:15:00 -- bash kvhack/notes/r5a_eval.sh"
# or, on a node reached with a /work venv:  R5A_PY=/work/\$USER/.../bin/python R5A_PYPATH=<pyarrow target> ...
```

It prints one `P`/`ratio`/`kept_frac` line per arm plus the paired difference on the common items.

## What the CPU work already says about the outcome (prediction, not measurement)

At the same mean keep .11307, **max-min water-filling is dominated by the plain per-cell uniform budget on the very
statistic it optimises**: total coverage 71.50 vs 79.09 (mean coverage .2483 vs .2746), because equalising the floor
takes budget from cells where KVzap is nearly exhaustive. It only wins on the floor (.1974 vs .0403). The control's
own total is 40.33 — half of uniform — and it is the arm that reads 92.14.

So the two monotone stories both put `mm` at or below `uni`:

* if P tracks *retained mass*, `control (40.3) < mm (71.5) < uni (79.1) < greedy (81.5)` and the control's 92.14 is
  already 45–73 points above the arms with more mass (r2a 47.67, r3a 19.21) — the ordering is inverted;
* if P tracks *concentration*, the control is the most concentrated arm and wins again.

Either way `mm` is the arm that moved halfway in the direction that has lost twice, and `uni` (r2a's 47.67) is the
ceiling of the family. My prediction stands: **P(mm) ≤ P(uni) < P(kvzap)**, and the one thing worth measuring is
whether `mm` sits closer to 47 or to 92 — i.e. whether the 5.2× floor lift is worth anything at all.
