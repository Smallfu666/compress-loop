# ds-r4b — KVzap's cross-head budget + attention's within-head order (keep .12)

Round 4b, 2026-12-12, branch `search/ds-r1b`. The axis: split the selection into two decisions and give each
one the signal that is good at it — **how many rows a (layer, head) cell keeps** from KVzap's score
distribution (the starvation structure is right: KVzap starves 193 of 288 cells to under half the fair share),
and **which rows inside a cell** from the prefill attention mass.

## 1. Prereg (written before the GPU run)

- Arm: `KVH_SEL=hybrid`, `KVH_KEEP=0.12 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_NORM_K=row KVH_ATTNQ=1024`,
  `--unit head --fit all`, packed from `solutions/v13.py` (r3c's codec, unchanged except the new selector).
- Control: r3a's KVzap arm at the identical config and slice — **P 92.14, ratio 101.96**, 26 items, RULER
  dev s16 (`--skip 4 --per-task 2`), identity score sum 22.90, agnostic protocol.
- Ceiling: 100× @ 92.8 (three-slice control average). The hybrid keeps KVzap's row counts, so it pays KVzap's
  bytes unless the mass-preferred rows cost more (r3b measured +4.6% for the pure mass arm).
- **drop_if: hybrid − control < +2.0 P on the paired 26 items → the axis is dead.** Secondary: if the CPU
  dropped-mass target does not improve by 20% over pure KVzap, do not spend GPU at all.

## 2. CPU evidence (`tools/ds_r4b_cpu.py`, 11 s, tensor `out/attn_kvzap_16k.pt` sha 22f6e178)

```
uv run --frozen python kvhack/tools/ds_r4b_cpu.py --tensor <shared>/attn_kvzap_16k.pt --keep 0.10 0.12
```

The tensor is 36 × 8 × 16384 KVzap scores and the same shape of prefill mass (1024 sampled queries, stride 16).

**Structural fact that decides the axis:** mass sums to **exactly 4.0** in every cell (hq/hk = 4), so attention
mass carries *zero* cross-cell information. It can only ever rank inside a cell. This is why the global mass
top-k at keep .12 hands every cell 11.0–13.2 % of the budget while KVzap hands 3.8–18.9 %: mass is not
measuring importance, it is measuring peakedness.

| keep .12, 26-item slice-independent | dropped mass | vs kvzap | Jaccard vs kvzap | kvzap rows kept | cells < ½ fair |
|---|---|---|---|---|---|
| kvzap (control) | 0.6205 | 1.000 | 1.000 | 1.000 | 193 |
| **hybrid** (kvzap budget, mass order) | **0.4794** | **0.773** | 0.505 | 0.671 | 193 |
| mass budget, kvzap order | 0.5219 | 0.841 | 0.232 | 0.376 | 49 |
| mass (r3a's arm, P 19.21) | 0.2982 | 0.481 | 0.137 | 0.241 | 49 |

So the hybrid improves the dropped-mass target by **22.7 %** at keep .12 (20.7 % at keep .10) — it passes the
20 % gate, barely, and only because the budget is held fixed. The 2 × 2 says the two factors are not additive:
budget alone 16 %, order alone 23 %, both 48 %.

**The gate is circular and I say so before the GPU run:** the objective is the same prefill mass the arm
selects on. r3a's pure mass arm scores *better* on it (0.2982, −52 %) and its P is 19.21. Passing this gate
cannot imply a P gain; it only rules out "the hybrid is not even better on its own objective".

Two more measured facts:

- **Within-cell Spearman(KVzap, mass) = −0.030** (median −0.024, 16k tensor; −0.006 on the 4k tensor),
  global +0.065. The +0.148 in the round-2 note is not reproducible on the shared proxy: inside a head the two
  rankings are uncorrelated, not weakly positive.
- Within-cell Spearman(mass, position prior) = 0.041 — the mass ordering is *not* a recency proxy either; it is
  mostly idiosyncratic. The hybrid still drifts early (mean body position 0.450 vs 0.527, first-quartile share
  0.290 vs 0.213) because early rows are seen by more of the sampled queries.

## 3. Guard (CPU, no model)

`python kvhack/notes/r4b_cpu_check.py --n 400` — round-trips the packed candidate on a fake 36-layer cache:
36 layers returned, finite, mask a prefix, sinks + forced tail present, kept fraction 0.3300 = expected.
Selection-only check at n = 1200 (`keep .12`, so the tail floor no longer binds): hybrid per-cell counts are
**identical to the KVzap counts in all 288 cells** (41 334 rows) while the row sets differ, body-row Jaccard
0.892 — the budget is untouched and the order is what changed. This is the invariant the arm claims.

## 4. GPU

One job, `dsrun r4b --time 00:10:00 -- bash kvhack/notes/r4b_eval.sh`, one arm, 26 items, paired against r3a's
control rows on the same items.

## 5. Result

See `claim` / `drop_if` in the report.
