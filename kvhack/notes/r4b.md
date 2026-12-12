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

## 5. Result — the axis is dead, and the budget half is the part that was right

One job (`1019268`, 13 items × 2 arms, sacct 4:22), both arms in the same allocation on the same items:

| keep .12, 13 s16 items | P | ratio | bytes | t/item | t_compress |
|---|---|---|---|---|---|
| kvzap control | **88.75** | 101.95× | 314.32 MB | 14.3 s | 3.5 s |
| hybrid (kvzap budget, mass order) | **63.75** | 103.57× | 309.41 MB | 15.0 s | 3.5 s |

Paired: **−25.0 P**, mean −1.92 per item, median 0, min −8.33, max 0; **0 items better, 6 worse, 7
identical**. The hybrid codes 1.6 % *fewer* bytes than the control, so the loss is the ranking, not the
representation. Losses are retrieval-shaped — `niah_single_2` and `niah_single_3` 1.00 → 0.00, `vt` 1.00 →
0.60, `multiquery` 1.00 → 0.75, `multivalue` 0.75 → 0.50, `cwe` 0.90 → 0.80 — the same families the pure mass
arm zeroed.

**The half of the hypothesis that survives is the budget.** r3a's pure mass arm at the same keep is P 19.21.
Holding KVzap's cell counts and swapping only the within-cell order recovers **+44…47 P of the ~69.5 P** that
pure mass selection loses (this slice's control is 88.75 vs r3a's 92.14 on 26 items, so the slice is ~3.4 P
harder). So KVzap's cross-head budget is load-bearing — and the intra-head order is not "weak but positive",
it is **actively wrong**: inside a fixed budget it still costs 25 P, and on the shared proxy the within-cell
Spearman is **−0.030**, not the +0.148 the round-2 note reported.

`drop_if` FIRED (hybrid − control < +2.0 P). The CPU gate did *not* fire — it passed at 22.7 % — and the arm
still lost 25 P. That gate scores the arm against the same prefill mass it selects on; it should not be used
again. What is still open is the mirror: keep KVzap's order everywhere and reallocate only the **counts** (a
floor on the 193 starved cells), which is the one form of "the budget is the good half" that has not been run.

## 6. Environment note (cost three job starts)

The 8gpus image changed mid-round: on `25a-hgpn001/008/020` `python` is 3.9.21 with no torch, `/opt/sglang`
does not exist, and the `python 3.12.16 + torch 2.14.1+cu130` in r3a's `job.log` is gone from the login node
too. The eval script now carries its own interpreter — a `/work` venv (uv, python 3.12.12, torch
2.14.1+cu130, **transformers pinned 5.19.0**: 5.27.1 demands an online `kernels-community/rotary` the offline
cache does not have, accelerate, pyarrow 26.0.1). Also: per-item cost on this image is ~14 s, and the first
selector implementation added 10 s of `t_compress` on top (288 argsorts, each followed by a device sync);
vectorising it to one sort plus one scatter brought `t_compress` to 3.5 s. 26 items × 2 arms cannot fit the
15-minute per-job cap, which is why this is 13 items.
