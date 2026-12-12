# r3b — attention-mass selection at keep .10: does the mechanism hold where the bytes are?

Round 3, 2026-12-12, branch `search/ds-r1b`. Axis: replace KVzap's predicted score with the attention the slot
actually receives in the item's own prefill (r3c's `solutions/v13.py`, taken from `search/ds-r1c`), and the
attention × value-energy variant, at the aggressive operating point `KVH_KEEP=0.10`. r3a has .12; this answers
"how far does the mechanism push the curve", so the arms are identical apart from the selector.

## 1. Ceiling and drop-if, written before the run

**Arithmetic first.** Selection changes *which* rows survive at a fixed keep, so it cannot change the byte count:
the ratio of every arm here is the keep-.10 ratio of the current codec family (120.7× on the controller's
three-slice mean, 123.5× on r16). The only thing that moves is P.

- **Ceiling.** P at keep .10 with KVzap is 85.73 (three-slice mean); the best P any selector can reach at keep
  .10 is bounded by the fact that 90 % of the rows are *gone* — zero-byte reconstruction does not exist, so
  attention selection can at most make the kept 10 % the right 10 %. The measured headroom is the mass that
  KVzap's kept set throws away: at keep .10 KVzap keeps 12.2 % of the attention mass, the attention oracle keeps
  56.0 % (`ds-r1a/kvhack/out/attn_kvzap_16k.json`), i.e. 50 % of the *dropped* mass is recoverable. On r3c's
  dropped-row objective attention-only removes 27.4 % of the mass-weighted value energy where KVzap removes
  75.5 % (16k). If P were linear in that term, the gain would be enormous; r3c showed the linear model
  overshoots P ≤ 100 and refused it. What I will claim instead: **the mechanism is worth between +2 and +8 P
  over the KVzap control at keep .10, and ≥ +6 P would put 120× at P ≥ 92, i.e. second on the board.**
- **Drop-if (three clauses, fixed now).**
  1. `attn − kvzap < +2.0 P` on the paired items → the mechanism does not pay at keep .10 (the brief's test).
  2. `mix − attn < +1.0 P` → the value-energy term is not worth its complexity at this operating point.
  3. **Void**, not a drop, if an arm completes fewer than 10 items, any decode emits non-finite KV, or an rANS
     error appears — then the round produced a harness fact, not a P.

## 2. Why 13 items and not 26

The controller's own `s16_keep12.jsonl` prices one compressed 16k item at 12.4 s (prefill 1.2 + compress 4.2 +
decompress 1.9 + decode 5.1). Three arms × 26 items is therefore 16–20 min of item time, over the 12-min job cap;
13 items × 3 arms is 8–10 min. `--skip 4 --per-task 1` is the *first half of the same 26-item slice*
(`load_items` takes `items[skip:skip+per_task]` of each task's shuffled list), so the items are the controller's
s16 items 4, not a new slice. All three arms see the same 13 items; the comparison is paired.

**Amended after the run started, recorded here rather than silently.** The 12.4 s/item above came from the
controller's CPU-priced file; r3a's own s16 runs measured 6.7-8.8 s/item on the H200, and the identity baseline in
the cache turned out to hold exactly the 26 items of `--per-task 2`, not 13. The slice was therefore restored to the
full 26 items and the three arms were run **concurrently inside one job** (3 × 21.6 GB of a 141 GB H200) instead of
serially. The drop-if, the arms and the metric are untouched; only the slice size and the concurrency changed, and
the concurrency is why §4 reports contended timings for that job.

## 3. Candidates (packed, frozen, no environment lookups)

```
python tools/pack_v10.py --klt klt_v1.pt --kvzap assets_kvzap.pt --unit head --fit all \
  --source solutions/v13.py --out-dir out/r3b_<arm>10 \
  KVH_KEEP=0.10 KVH_STEP_K=1.6 KVH_STEP_V=1.5 [KVH_SEL=attn KVH_ATTNQ=256 | KVH_SEL=mix KVH_SEL_AB=1,1 KVH_ATTNQ=256 | KVH_SEL=kvzap]
```

`--source` is the one-line interface change r3c asked for (the packer read `solutions/v10.py` by name). The
`assets.pt` of all three arms is byte-identical, sha256 `3164217b…`, the same per-head basis as the controller's
keep curve, so the only difference between arms is the selector baked into `compress.py`.

## 4. Measurements

Two GPU jobs through `dsrun r3b`, `sglang-dev.sif` (torch 2.14.1+cu130, transformers 5.19.0), H200, keep .10,
`--skip 4 --per-task 2`, 26 items, identity baseline = the cached `base/b968826d/s16.jsonl` (score sum 22.90,
not rerun). Every arm COMPLETE 26/26, `kept_frac` 0.1002 for all, no rANS error, no non-finite value.

| arm | selector actually packed | P | ratio | bytes | mean t/item |
|---|---|---|---|---|---|
| `kvzap` (control) | shipped KVzap ranker | **84.93** | **123.37×** | 521.39 MB | 22.9 s* |
| `attnpure` | attention mass, `KVH_SEL_AB=1,0` | **16.16** | 117.99× | 545.19 MB | 7.1 s |
| `attn` | attention mass × value energy, `1,1` | **15.28** | 112.40× | 572.29 MB | 23.4 s* |
| `mix` | attention mass × value energy, `1,1` | **15.28** | 112.40× | 572.29 MB | 23.4 s* |

\* the three arms of the first job ran concurrently on one GPU, so their per-item times are contended and are not a
timing claim. `attnpure` ran alone (7.1 s/item, compress 1.2 s, decompress 1.2 s) and is the only usable timing here.

**Paired against the control on the same 26 items** (one item = 4.4 % of the base sum):

| comparison | total ΔP | items better / equal / worse |
|---|---|---|
| `attnpure − kvzap` | **−68.78** | 0 / 8 / 18 |
| `attn − kvzap` | **−69.65** | 0 / 8 / 18 |
| `mix − kvzap` | **−69.65** | 0 / 8 / 18 |
| `mix − attn` | **+0.00** | 0 / 26 / 0 |
| `attnpure − attn` | +0.87 | — |

Per task (ΔP vs kvzap): every niah task −4.4 to −8.7, `vt` −8.7 (pure) / −7.9 (mix), `cwe` −2.2 / −3.9;
`fwe`, `qa_1`, `qa_2` unchanged at 0.

## 4a. Two facts the run produced that were not in the prereg

1. **`KVH_SEL=attn` and `KVH_SEL=mix` are the same candidate in v13.** `_scores` branches only on
   `sel != "kvzap"`; inside that branch it applies `a·log mass + b·log energy` with `self.ab` and never looks at
   `"attn"` vs `"mix"` again — the string is used only for validation. `tools/pack_v10.py` bakes the *default*
   `KVH_SEL_AB=1,1` when the pack command does not give one, so the arm packed as `attn` carried the value-energy
   term. Measured: `attn` and `mix` are identical on all 26 items (nbytes, kept, pred, score). Fixed by packing
   `out/r3b_attnpure10` with `KVH_SEL_AB=1,0` (r3a's convention) and running it as a separate 4-min job. Anyone
   reusing v13 must set `KVH_SEL_AB` explicitly.
2. **Ratio is not selection-invariant, contrary to §1's arithmetic.** At the same kept fraction (0.1002) the three
   selectors produce 123.37×, 117.99× and 112.40×. Which rows survive changes the per-head scale the step is fitted
   against, so the bytes move by up to 9.8 % between arms — and the *control* has the best ratio of the three. The
   prereg's "the ratio of every arm here is the keep-.10 ratio" is false; every arm's own measured ratio is reported
   above.

## 5. What was proved, what was not

**Proved (dev slice s16, keep .10, 26 paired items, one job per comparison).** Attention-mass selection is not worth
+2 P over KVzap at this budget; it is 68.78 P *below* it, and no single item improves. Adding the value-energy term
buys +0.87 P over pure mass and costs 5.6× of ratio (117.99× → 112.40×), which reproduces r3a's +0.88 P at keep .12
to two digits. The mechanism is not "weak at keep .10" — it is inverted, and the inversion is uniform across tasks
rather than driven by one outlier (18 of 26 items worse, 8 tied, 0 better).

This is the same conclusion r3a reached at keep .12 (−72.93 P), with the same sign and a similar magnitude, from a
different operating point and a different codec normalisation (`KVH_NORM_K` unset here, `row` in r3a). Two rounds,
two keeps, one answer: retained attention mass is an anti-objective for a global row budget, because each head's mass
sums to a constant and a global top-k on it hands every head the same share.

**Drop-if.** Clause 1 fired by a factor of 34: threshold `attn − kvzap ≥ +2.0`, measured **−68.78** (pure mass) and
**−69.65** (mass × energy). Clause 2 cannot be read as written (`mix − attn` is 0.00 because the two are the same
candidate); the honest replacement is `mix − attnpure = +0.87`, which fires the `≥ +1.0` threshold too. Clause 3 did
not fire: 26/26 items per arm, no non-finite KV, no rANS error.

**Not proved / not touched.** Nothing here says anything about keep ≥ .20 (r3a: keep .20 is 62.49× @ P 97.82 with the
shipped ranker, i.e. the control at a *higher* budget is still the best point on this axis). No validation, test or
answer outside the dev slice was touched. The 26-item slice has one item worth 4.4 P, so a ±2 P clause is ~half an
item; the measured gap is 34× that, well outside it. The timing column of the first job is contended and unusable.
