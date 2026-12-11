# v16_tail: the forced tail length as a knob (KVH_TAIL), CPU prototype

**Status: CPU prototype only. No GPU job, no SU spent, no submission, no evaluator or harness change.** Candidate
branch `research/kimi-tail-worker`. Files: `kvhack/solutions/v16_tail.py`, `kvhack/tests/test_v16_tail.py`, this note.
Nothing here is a quality claim and nothing here is a 150x claim.

Criteria: CPU only, no GPU preregistered. The prototype is judged on three things and nothing else: (1) unset or
`KVH_TAIL=128` is bit-identical to v10, (2) 64/32 move the forced-tail mask and the budget floor, (3) a short context
and a zero tail stay safe (no NaN, no empty cache). Quality, P and throughput are out of scope for this note.

## What changed, and what did not

`v16_tail.py` is `solutions/v10.py` with one setting: `ntail = min(KVH_TAIL, nbody)` instead of `min(TAIL, nbody)`,
where `TAIL = 128` stays the default when the variable is unset or empty. `KVH_TAIL` must be a whole number `>= 0`;
`-1`, `1.5`, `abc` raise. Selection, the scorer, the basis, the step/`KVH_TAILSTEP` path, sink 4-bit rows, rANS,
RoPE and the decoder are untouched. `KVH_TAILSTEP` keeps its v10 meaning (a step multiplier for the tail rows), which
a test pins: the step header is equal at tail 32 and 64 while only `ntail` moves.

`decompress()` reads `ntail` from the object, so it never looks at `KVH_TAIL`: a v16 object decodes with a v10
instance and with `model=None`, and vice versa (tested).

## Parity line

`test_unset_and_128_are_bit_identical_to_v10`, for the head and the layer unit, unset and explicit 128: same key
order, same dtypes, same tensor values, same `torch.save` bytes, same `decompress` output, and each module decodes
the other's object.

## The floor the knob moves

The budget in `_select` is `m = max(round(KVH_KEEP * slots), forced)`, with `slots = L*H*nbody` and
`forced = L*H*ntail` for the head unit (`L*ntail` for the layer unit). The floor wins when
`KVH_KEEP * nbody < ntail`, and then every kept row is a tail row. Prior record from the task brief, 4k QA at
keep .05: 31,522 free body slots against 36,864 forced tail rows, so zero free slots; that arithmetic is quoted, not
re-measured here.

## Measured on the CPU fixtures

Synthetic cache, D=16, L=3, H=2, N(0,1) rows plus a per-head offset, steps 0.05/0.05, tailstep 1.0, `KVH_KEEP=.05`.
`save` is the whole `torch.save` object (so it carries the fixed per-layer `mu`/`s` and the sink bytes, ~700 B);
`rans` is the coded symbols only.

| fixture | KVH_TAIL | kept rows | forced tail rows | free slots | save B | rans B | bits/kept row |
|---|---:|---:|---:|---:|---:|---:|---:|
| n=302, 82 scored | 128 | 768 | 768 | 0 | 31009 | 23710 | 247.0 |
| n=302, 82 scored | 64 | 384 | 384 | 0 | 21089 | 13762 | 286.7 |
| n=302, 82 scored | 32 | 192 | 192 | 0 | 15905 | 8644 | 360.2 |
| n=2002, 400 scored | 128 | 768 | 768 | 0 | 32353 | 23798 | 247.9 |
| n=2002, 400 scored | 64 | 600 | 384 | 216 | 28065 | 19498 | 260.0 |
| n=2002, 400 scored | 32 | 600 | 192 | 408 | 28065 | 19436 | 259.2 |

Reading: on n=302 the 128 floor is 42.7 % of all body slots, so shortening the tail only removes rows (kept 768 -> 384
-> 192, save -32.0 % -> -48.7 %). On n=2002 the floor is above the keep budget only at 128: kept drops 768 -> 600 and
the 216/408 slots the floor was eating become ordinary selected body rows. The bytes per kept row barely move
(248 -> 260), i.e. the codec is the same and only the budget changed. These are 16-dim toy objects: the byte deltas
must not be extrapolated to Qwen3-8B, to a real keep ratio, or to the 150x target.

## KVH_TAIL=0

Accepted, and it still protects sinks: the first `SINK` tokens go through the v10 4-bit path before selection, and
the test checks their relative error is below 1e-2 with no tail at all. It does not force the last tokens, so the mask
must come from the keep budget alone; a budget that rounds to zero rows (keep 0 with tail 0) is refused with one fixed
sentence instead of writing a sinks-only cache. keep 0 with tail > 0 keeps v10's behaviour (tail rows only).

## Negative conditions

- A short tail gives up recent-token protection. The last tokens are what local structure and recency use; at tail 0
  the most recent token survives only if the KVzap score ranks it in. This prototype measures bytes, not that loss.
- No quality evidence exists here: no Qwen3-8B, no RULER/MRCR/LongBench item, no GPU, no P number. A smaller tail can
  even cost more bits per kept row (286.7 and 360.2 on n=302), because the same overhead is spread over fewer rows.
- A bytes ratio on a synthetic fixture is not a speedup. 150x needs the measured P at the measured ratio on real
  items; nothing in this note supports it, and no result here should be read as "shorter tail -> higher ratio".
- `tools/pack_v10.py` does not bake `KVH_TAIL` (it bakes `solutions/v10.py` only). Packing this variant for a
  submission would need the value baked in; that tool is out of scope here and was not touched.

## Reproduce

```
uv run --frozen python -m pytest -p no:cacheprovider -q kvhack/tests/test_v16_tail.py
uv run --frozen python -m pytest -p no:cacheprovider -q kvhack/tests
```
