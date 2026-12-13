# r3a — P of attention-mass and mixed selection at keep .12 (issue #21), prereg

**Preregistered before the measured run.** One GPU job (`dsrun r3a`), dev slice s16 = 16k, `--skip 4 --per-task 2`,
26 items, identity baseline = the cached uncompressed run on the same items
(`$KVH_STORE/base/b968826d/s16.jsonl`, 26 items, score_sum 22.9).

## Provenance: the selector is r3c's, not a second implementation

`kvhack/solutions/v13.py` is taken verbatim from `search/ds-r1c` (`git checkout search/ds-r1c --
kvhack/solutions/v13.py`, commits `288d26b`, `e4ff3bd`). It gives `KVH_SEL={kvzap,attn,mix}`,
`KVH_SEL_AB="a,b"`, `KVH_ATTNQ`; `attn` is `a·log mass` and `mix` is `a·log mass + b·log energy` with
`energy = ‖v_t − mean_v‖²`. The KVzap path and the codec body are untouched by that diff, so the control here is the
shipped ranker.

`tools/pack_v10.py` gained `--source` (default `solutions/v10.py`, so nothing else changes) because it hard-coded
`v10.py`; r3c noted the need and did not do it. That is the only shared-tool change this round.

## Arms (keep .12, identical codec, identical assets sha256 `3164217b…`, all packed from `solutions/v13.py`)

| arm | `KVH_SEL` | `KVH_SEL_AB` | compress.py sha256 | role |
|---|---|---|---|---|
| `v13_kvzap` | kvzap | 1,0 | `d7e23bb0…` | control: the shipped ranker at the same budget |
| `v13_attn` | attn | 1,0 | `4a0ba6ee…` | **primary**: measured attention mass alone |
| `v13_mix` | mix | 1,1 | `39c30060…` | secondary: mass × value energy (r3c: −12 % on dropped-row damage) |

Common: `KVH_KEEP=0.12 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_NORM_K=row KVH_ATTNQ=1024`, `--unit head --fit all`,
basis `klt_v1.pt` sha `a3fda41b…`, scorer `assets_kvzap.pt` sha `165f42f7…`.

`KVH_ATTNQ=1024` (r3c's default is 256) so the eval's mass estimate is the one the proxy evidence was computed on
(`out/attn_kvzap_16k.pt`, 1024 strided queries) — the selector and the evidence then differ only in the data.

## Decision rule (fixed before the run)

* **Primary**: `v13_attn` vs `v13_kvzap`, same 26 items, paired. **Drop the axis** if
  `P(attn) − P(kvzap) < 2.0`. One item is 4.4 % of the base score sum (22.9), so 2.0 points is ~2 items: above item
  noise, below the +6 the ceiling needs.
* **Ceiling**: keep .20 measured 62.49× @ P 97.82; keep .12 at the same codec is 104× (arithmetic below). If the
  ranker puts P back at the keep-.20 level, the candidate is 104× @ P ≈ 95-96 and worth submitting.
* **Secondary, reported not decisive**: `v13_mix`. r3c's proxy says −12 % distortion vs attention alone, which they
  price at +1 to +2 P — under the single-slice noise, so the eval decides.

## Arithmetic

`ratio = 2 bytes per KV value ÷ bytes per value`. Same codec, same steps: 62.49× at keep .20 → 62.49 × .20/.12 = 104×
at keep .12, minus what sinks, the forced 128-row tail, per-head row codes and the rANS framing add (the run reports
the real bytes). The prize is P at 104×, not ratio.

## CPU evidence (no GPU; `notes/r3a_cpu_check.py` + the three-arm guard)

1. **The shipped `_mass`/`_measure` is the measurement.** The packed candidate's mass against a brute-force causal
   softmax mass, small case: max abs error 5.3e-08 on values up to 0.73.
2. **All three arms run and are rate-neutral.** Fake 36×8×1600 cache, same prefill q/k/v: kept 0.1222 for every arm
   (configured .12 + forced 128-row tail), identical archive tensor bytes (206 232), all values finite, every layer
   returned, each head's mask a prefix with sinks and tail present.
3. **The arms really keep different rows.** Body-row Jaccard: kvzap↔attn 0.519, kvzap↔mix 0.519, attn↔mix 0.897.
4. **Mass retention at keep .12 on the 16k proxy** (36×8×16252 body slots, sink 4 / tail 128 excluded):

| ranker | mass retained |
|---|---|
| KVzap (control) | **0.147** |
| attention mass | **0.599** |
| random | 0.120 |

## Also running (supplementary, from the implementation I had already packed when the handoff arrived)

A job launched before this handoff measures three arms packed from the *earlier* `v13.py` (r2a's): raw mass
(`KVH_SEL=attn`, no log) and a per-head rank-normalised variant. They are the same codec and the same items, so
`P(raw mass) − P(log mass)` is a free fourth comparison: raw vs log is the one part of the selector the two
implementations disagree about. Reported as supplementary; the decision above uses `v13_*` only.

## What this cannot show

The proxy is public prose, the slice is 26 RULER items, and mass retention is not "the answer was right" — sinks and
filler carry mass too. This run decides whether the ranker change is worth anything at this budget, not whether the
axis reaches 137×. Per K2 only the dev aggregate comes back; no validation, test or answer outside the dev slice is
touched.

## Measured (dev slice s16, 26 items, identity-relative P, same kept fraction for every arm)

| arm | ranker | P | ratio | kept | max_t |
|---|---|---|---|---|---|
| `kvzap12` / `v13_kvzap` | shipped KVzap score | **92.14** | **101.96×** | 0.1202 | 10.6 s |
| `attn12` | raw attention mass, 1024 queries | **19.21** | 97.83× | 0.1202 | 12.5 s |
| `v13_attn` | log attention mass (r3c), 1024 queries | **19.21** | 97.77× | 0.1202 | 12.9 s |
| `attn12r` | per-head rank of the mass | **19.21** | 94.63× | 0.1202 | 11.4 s |
| `v13_mix` | log mass + log value energy (1,1) | **20.09** | 93.07× | 0.1202 | 12.4 s |

Two jobs: `1018060` (kvzap12, attn12, attn12r; 12 min) and `1018130` (v13_attn, v13_mix; 14 min). The control was
measured twice independently — r2a's earlier run of the same `compress.py` (sha `1f66735d…`) got the same P 92.14 and
the same 101.96×.

**Drop-if fired by a factor of 36.** Threshold was `attn − kvzap ≥ +2.0`; measured **−72.93**.

Two implementations of the mechanism (raw mass, and r3c's log mass with a different query stride) land on the same P
to the digit — 23 of 26 items score identically — so this is the mechanism, not an artifact of one implementation.
Per-head rank normalisation changes the bytes (94.63×) but not the score. Mixing in value energy, r3c's −12 % on the
dropped-row damage, buys **+0.88 P** and costs 4.7× of ratio; it is still 72 points below the control.

## Why: attention mass is an equalising objective, and equalising is what destroys P

Each head's softmax mass sums to `hq/hk = 4.0` by construction, so a *global* top-k on mass hands every
(layer, head) nearly the same share of the budget. On the 16k proxy at keep .12:

| ranker | per-kv-head share of the budget | (layer, head) cells under half the fair share | mass retained |
|---|---|---|---|
| KVzap | 3.8 %–18.9 % | **192 / 288** | 0.147 |
| attention mass | 11.0 %–13.2 % | 61 / 288 | 0.599 |
| attention, per-head rank | 12.5 % each (exact) | — | — |

The KVzap ranking starves two thirds of the cells and that is *correct*: it is the only ranker here that is free to
say "this head's rows do not matter". r2a reached the same conclusion from the other side, with a per-head z-scored
KVzap score that forces an equal per-head budget: P 47.67. Attention mass is that equaliser by construction, so it
collapses hardest.

**The proxy was wrong in a specific, now-reproducible way.** Retained attention mass ranked the selectors
0.599 > 0.147 while P ranked them 19.21 < 92.14. Retained mass is not a valid objective for a global budget: it
rewards exactly the allocation that destroys the model. Any future selection work on this task should be scored by
something that carries each head's output magnitude (mass × ‖W_O h‖, or a measured downstream effect), not by mass.

## Consequence for the round

At keep .12 the *control itself* is at P 92.14 — 2.86 points below the public 95 gate — at 101.96×. So keep .12 was
never submittable with the shipped ranker either: the axis had to deliver +3 points, not +6, and it delivered −73.
The 104×/101.96× point is out of reach without a ranker that beats KVzap *and* a keep budget above .12.
