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
