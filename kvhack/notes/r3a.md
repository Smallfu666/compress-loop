# r3a — selection by measured attention mass at keep .12 (issue #21), prereg

**Preregistered before the run.** One GPU job (`dsrun r3a`), dev slice s16 = 16k, `--skip 4 --per-task 2`, 26 items,
identity baseline = the cached uncompressed run on the same items (`$KVH_STORE/base/b968826d/s16.jsonl`).

## The claim under test

At keep .12 the budget is 104× (arithmetic below). KVzap's linear score ranks the *kept* set against attention
(R_a = 0.553 inside the keep-.12 set, measured round 2), and on the whole body it retains 0.147 of the attention mass
where a correct ranker retains 0.599 (CPU, `out/attn_kvzap_16k.pt`, below). The axis: rank slots by the attention
mass they actually receive from the document's own prefill queries, computed inside `observe_prefill` where the
harness hands over the full prefill q,k. Question-agnostic by construction — no question, answer or side information.

## Arms (all keep .12, identical codec, identical assets sha256 `3164217b…`, packed from HEAD `solutions/v13.py`)

| arm | `KVH_SEL` | `KVH_SELNORM` | compress.py sha256 | role |
|---|---|---|---|---|
| `kvzap12` | kvzap | none | `1f66735d…` | control: v10's ranker at the same budget |
| `attn12` | attn | none | `c180c749…` | **primary**: raw global top-K by measured mass |
| `attn12r` | attn | headrank | `fa38d891…` | secondary: same mass, per-head rank so heads compete evenly |

Common config: `KVH_KEEP=0.12 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_NORM_K=row KVH_NQ=1024` (`--unit head --fit all`,
basis `klt_v1.pt` sha `a3fda41b…`, scorer `assets_kvzap.pt` sha `165f42f7…`).

`attn12r` exists because the raw mass is not on a common scale across heads and layers: at keep .12 on the 16k proxy
the per-layer share of the budget runs 0.96 %–5.31 % (fair share 2.78 %, ten layers under 2 %). Equalising it costs
almost nothing in retained mass (0.575 vs 0.599), so the arm answers "did the axis fail, or did the scale fail?".
It is a secondary hypothesis, not the primary test.

## Decision rule (fixed now)

* **Primary**: `attn12` vs `kvzap12`, same 26 items, paired. **Drop the axis** if
  `P(attn12) - P(kvzap12) < 2.0`. One item ≈ 0.9 points here (26 items, base score_sum 22.9 → one 1.0-scoring item
  is 4.4 %), so 2.0 points is ~2 items: above the item noise, below the +6 the ceiling needs.
* **Ceiling check**: +6 points (P back to the keep-.20 level) is what would make 104× worth submitting.
* **Secondary, reported but not decisive**: `attn12r`. If `attn12` dies and `attn12r` clears +2, the axis survives in
  its normalised form and the follow-up is a per-layer-budget arm; if both die, the axis is dead.

## Arithmetic: what 104× means, and what the ceiling is

`ratio = 2 bytes per KV value ÷ bytes per value`. Keep .12 with this codec at 16k: the last measured point of the
same codec family at keep .20 is ~62.5× at P 97.8; 62.5 × 0.20/0.12 = 104×, and the real bytes come from the run
(they include sinks, the forced 128-token tail, per-head row codes and the rANS stream, so expect a little under
104×). The prize: if attention ranking puts P back at the keep-.20 level (97.8 at keep .20, i.e. +6 over the
keep-.12 control), the candidate is 104× @ P ≈ 95-96, versus the current 62.49× @ 97.82.

## CPU evidence already in hand (no GPU, all on the shared 16k proxy tensor)

1. **The shipped `_mass` is the measurement.** `notes/r3a_cpu_check.py` compares the packed candidate's `_mass`
   against a brute-force causal softmax mass on a small case: max abs error 5.3e-08 on values up to 0.73.
2. **The codec runs.** Same file: `observe_prefill` → `compress` → `decompress` on a fake 36×8×1600 cache keeps
   12.22 % of the rows (configured .12, forced tail 128), every layer returns, each head's mask is a prefix, sinks and
   tail present, all values finite. The attention arm and the KVzap arm keep different rows (body Jaccard 0.518) and
   the attention arm retains 3.8× more of the same cache's mass (0.163 vs 0.043, random rows would be 0.120).
3. **Mass retention at keep .12 on the 16k proxy** (36×8×16252 body slots, sink 4 / tail 128 excluded):

| ranker | mass retained | note |
|---|---|---|
| KVzap (control) | **0.147** | Jaccard 0.110 with the attention set |
| attention, raw global | **0.599** | the primary arm |
| attention, per-head rank | 0.575 | equal per-layer budget |
| attention, per-layer rank | 0.584 | |
| random | 0.120 | |

Command: the inline python in this round's log; tensor `out/attn_kvzap_16k.pt` sha `22f6e178…`.

## What this run cannot show

The proxy is public prose, the dev slice is 26 RULER items, and mass retention is not "the answer got it right" —
sinks and filler carry mass too. So the run decides *whether the ranker change is worth anything at this budget*,
not whether the axis can reach 137×. Per K2 the dev aggregate comes back as numbers only; the run does not touch
validation, test or any answer beyond the dev slice's own scores.
