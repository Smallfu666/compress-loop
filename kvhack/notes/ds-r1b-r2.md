# ds-r1b round 2 — the forced tail/sink budget at keep .12: ceiling is +0.2…+0.9 P, cost is measured at −10

Round 2, 2026-12-12. Branch `search/ds-r1b`. Axis r2b: at keep .12, shrink the forced 128-row tail (and the
4-row sink) and give the freed bytes back to the body at the same archive size. No GPU spent (§5).

## 1. Overlap with #69 — partial, and it is the half that decides the axis

#69 (open, someone else) measures tail 128/64/32/16 at keep **.05** and **.20** with a 140× byte gate and a P
gate, holding keep fixed and spending the freed bytes on nothing. My question is the *reallocation* at keep
.12 — which #69 does not cover — but #69's `k20_t64` / `k20_t32` arms measure exactly the cost side of my
axis (what a shorter forced tail does to P). So the tail-count axis belongs to #69; I did not run a competing
arm and I did not spend GPU. What #69 does not have is the arithmetic in §3, which says its own arms cannot
pay for themselves.

## 2. What I measured (CPU, `kvhack/tools/dsr1b_tail.py`)

v10's own coordinates and quantiser for `captured/generic4k.pt`: K de-RoPE'd, per-head mean/scale, fitted
per-head KLT (`klt_v1.pt:head_all`), body step K 1.6 / V 1.5 (the 62.49× config, #65), tail at half the body
step, symbols binned into v10's rANS groups (half-octave of fitted spread / step) with the dead-column cutoff,
and the empirical per-group entropy of the resulting stream.

```
uv run --frozen python kvhack/tools/dsr1b_tail.py --kv $KV/generic4k.pt --klt $KV/klt_v1.pt \
  --keep 0.12 --tail 128 --steps 1.6,1.5
```

keep .12, 4k: 3928 kept rows per (layer, kind), of which **1024 are the forced tail** (8 heads × 128) and 2904
are free body slots.

| | bits/symbol | live columns | B/row | vs body |
|---|---|---|---|---|
| K body | 3.79 | 46.4 / 128 | 22.0 | 1.00 |
| K tail | 4.80 | 56.7 / 128 | 34.0 | **1.55** |
| V body | 3.34 | 63.9 / 128 | 26.7 | 1.00 |
| V tail | 4.24 | 64.0 / 128 | 33.9 | **1.27** |

So the forced tail is **26.1 % of the kept rows and 33 % of the payload bytes** at keep .12. My absolute
B/row is 1.31× the measured archive (payload-only estimate 7.60 MB against 603 979 776 / 104.41 = 5.78 MB):
the codec builds its rANS tables on the kept rows only, mine pool all body rows, which widens each group. The
**shares** below are internal ratios and do not depend on that calibration; the absolutes are marked.

**Selection accounting.** Of the 73 728 forced tail rows, only **12.4 %** would have been selected anyway by
the row-score proxy (top 3928 per layer-kind, tail not forced). The forcing is doing real work: 87.6 % of the
tail is there only because it is forced. So the *hypothesis's premise* holds — the tail is not redundant with
the body selection, and shrinking it does hand real slots back.

**Sink.** 4 rows × 128 values × 4 bit = 256 B per (layer, kind, head) = 147 kB per item = 1.9 % of the
payload. 4 → 1 saves 1.4 % of the archive (≈ +0.06 P by the slope below). Not worth a run on its own, and
attention sinks are the one thing the literature agrees must stay.

## 3. The reallocation arithmetic

Freed bytes = the 512 rows (tail 128 → 64) or 768 rows (→ 32) that stop paying the half-step price and pay the
body price instead; those bytes then buy extra body rows at the body price.

| tail | tail share | bytes freed | ratio if the bytes are kept | extra body rows | keep .12 → | P gain (slope) |
|---|---|---|---|---|---|---|
| 128 | 33.0 % | — | 104.41× | — | .1200 | — |
| 64 | 17.3 % | **4.7 %** | **109.5×** | +14 558 | **.1262** | **+0.21 … +0.56** |
| 32 | 8.9 % | **7.0 %** | **112.2×** | +21 836 | **.1293** | **+0.31 … +0.84** |

The P slope is from the controller's own sweep: 87.19 (.12) → 89.88 (.20) = 0.336 P per keep point; the
optimistic end uses 0.9 P/point, the local slope implied by #26's keep .15 → .12 (92.8 → 90.1). Both ends are
quoted because the .12→.20 slope is the flattest available.

**Ceiling: +0.2 P (tail 64) to +0.9 P (tail 32), if the removed protection costs nothing at all.**

## 4. The cost side is already measured, and it is −10

The repo has run the *milder* version of this intervention twice:

- `KVH_TAILSTEP=1.0` (#59, keep .20, tail rows still all present, only coded at the body step instead of half)
  = **−10 MRCR**, arm dropped. That removes ≈ 7 % of the archive — the same order as tail 128 → 64's 4.7 %.
- #62: a **256-token** tail (more protection) does not raise MRCR either, so the tail's value is not monotone in
  its length — but nothing in the repo has ever moved the tail in the *cheap* direction without losing ≥ 10.
- The round-1 dead list: short tail → 132× but **RULER 54**.

Value per byte, measured against measured: cutting tail bytes buys 0 P and costs 10; spending the same bytes
on body rows buys +0.2…+0.9 P and costs nothing. The tail's value per byte is therefore **12–50× the body's**,
against a drop-if of 2×. Axis dead.

## 5. Why no GPU

`dsrun r2b` would have to resolve +0.2…+0.9 P on 26 items whose own noise the controller put at ±2.5 P. The
CPU ceiling is a quarter of the noise floor and an eighth of #69's own P gate (one item ≈ 3.85 P). Paying
10 GPU-minutes for a measurement that cannot come out positive is what the skill's §3 forbids.

## 6. Correction to round 1

Round 1 priced a fully coded row at 24 B (128 × 1.5 bit). This round's measurement puts it at 22.0 B (K) /
26.7 B (V) at the real 1.6/1.5 steps, so a fully kept row is ≈ 0.32 B per 1 % of error, not 0.27, and the
patch's efficiency edge in r1's "fact 2" is 1.4× rather than 1.2×. The kill fact of r1 is unchanged: the
dropped rows are isotropic in the codec's basis (V is exactly m/128), so the patch's error reduction grows
linearly in the number of coordinates it touches — the 1.4× edge cannot pay for the mask difference.

## 7. Verdict

**Drop r2b.** The premise is true (87.6 % of the forced tail would not be selected), the byte share is large
(33 % at keep .12), and it still does not matter: half of it reallocated to the body is +0.21…+0.56 P, while
the mildest measured tail-byte cut already costs −10. What #69 should take from this: its `k20_t64`/`k20_t32`
arms are worth running only if they also *reallocate* the freed bytes to the body, and even then the expected
win is under 1 P — below its own one-item gate.
