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

(filled in after the job)

## 5. What was proved, what was not

(filled in after the job)
