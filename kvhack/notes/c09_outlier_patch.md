# c09: a 4-bit residual patch for v10's worst coded rows (CPU prototype)

Criteria: CPU only; no GPU preregistered

Status: prototype delivered and unit-tested on CPU. No GPU run, no RULER item, no official score and no ratio
measurement was made for this note. It does not claim 150x, nor any quality point. The numbers below are small
synthetic-fixture sizes and a derived memory bound, not the contest metric.

## What changed

`solutions/v14_patch.py` is `solutions/v10.py` plus one optional stage. With `KVH_PATCH_FRAC=0` (default) the
returned object, its `torch.save` bytes and the reconstruction are exactly v10's; `tests/test_v14_patch.py` compares
both field by field and bit for bit. With `KVH_PATCH_FRAC > 0` and the head unit:

1. After v10 rounds a coded body row, the encoder has `yhat = _reconstruct(q_masked, rec, shrink)` and therefore
   `r = y - yhat` in the transform (y) domain.
2. Each coded body row is scored by `sum(r^2)` in actual K/V units: `sum(r^2) * g_row^2 * s_head^2`, where `g` is
   the rownorm factor (1 when `KVH_ROWNORM=0`) and `s` is the stored fp16 per-head scale. `mu` is a shift and does
   not change the error. The score is deliberately unnormalised: a large row whose relative error is small is still
   the row a reader of the compressed cache sees wrong.
3. The budget is `N = round(KVH_PATCH_FRAC * 2 * L * H * nbody)` with `nbody = n - nsink`, i.e. counted on the
   original non-sink cache slots, never on kept rows. Keeping more or fewer slots does not move the patch budget.
4. Candidates are the coded body rows only (`rec["body"] & cmask.any(1)`); sinks are outside the transform and the
   tail rows are never candidates. The median gate is `score > KVH_PATCH_MEDIAN * median(all candidate scores)`,
   median 12 by default. It is applied after the cap: a row that passes both tests is stored, so the stored count is
   at most `N`; a failing median selects nothing and the object has no `patch` key at all.
5. A selected row stores its full `dv` residual, so its coded and its low-variance (uncoded) columns are both
   repaired. That second part is where most of the win is: an uncoded column rebuilds as zero, so its residual is the
   whole coordinate, not a rounding error.

Only the retained slots are patched on purpose. Rescuing an evicted row would need its index, its RoPE position and
a whole extra row per rescue; that is a different mechanism (and it changes the attention mask), so it is out of
scope for this round.

## Storage format (fixed)

`obj["patch"] = {"idx": int32 [P], "q": uint8 [(P*dv + 1)//2], "scale": float16 [P]}`

- `idx = (layer * 2 + kind) * 2**20 + coded_row`, `kind` 0 = K and 1 = V, `coded_row` is the row index inside that
  block's `layout` row axis. `idx` is nonnegative, strictly ascending and unique; `layer < L`, `coded_row < nrow`.
- `q` holds two nibbles per byte, low nibble first, in row-major order. A code is `round(r / scale)` clamped to
  `[-7, 7]`, stored as `code + 8` (zero residual is nibble 8); an odd `P*dv` pads the last high nibble with zero.
- `scale` is the fp16 `maxabs(r) / 7` of that row. `patch_quant` rebuilds the row through the *stored* fp16 scale
  and the stored bytes (`patch_dequant`) and refuses a result outside `scale/2`; the encoder never uses its
  pre-rounding floats, so both processes add identical values.

Byte formula per patched row: `dv/2` packed bytes + 2 scale bytes + 4 index bytes. The three tensors also carry the
usual `torch.save`/zip per-tensor overhead (measured below). All of it is inside the saved object, so the harness's
`nbytes` already counts it.

## Decoder

`_read_patch` fails closed on every field: key set, dtype/dim, non-empty, `scale` finite and nonnegative, `q` length
`(P*dv+1)//2`, `P <= cap`, `idx` nonnegative/ascending/unique, block in `[0, 2L)`, row inside that block, and the
row must be a coded body row of the same layout. A patch present with `KVH_PATCH_FRAC=0` at the decoder, or a
decoder with a smaller cap than the encoder's, raises instead of silently dropping residuals. The residual is added
to `y` before the inverse basis, `mu/s` and RoPE, exactly where the encoder measured it. `decompress` never touches
a model, the original KV, queries or the network: it only reads the saved object and the fixed assets.

## Measured on the small test fixture

Fixture `L=3, H=2, D=16, N=302, SINK=2, TAIL=8`, keep 1.0, step 0.05, `KVH_PATCH_FRAC=0.02`,
`KVH_PATCH_MEDIAN=0.5`, 3504 candidates, cap 72, all 72 selected:

| item | value |
|---|---:|
| `torch.save` bytes, no patch | 32417 |
| `torch.save` bytes, 72-row patch | 34136 |
| increase | 1719 |
| tensor bytes of the patch (1008 floor) | 1008 |
| torch.save overhead for the three tensors | 711 |
| 4-bit residual error / residual energy (`residual_rel`) | 0.0048 |

The same fixture with one constructed outlier (score about 10^5 x the 7.79 median) stores one row; that slot's
squared error drops from 9.9e5 to 5.6 (5.6e-6 of the no-patch error, 5.6e-6 of the slot's own energy) and the 4-bit
residual energy left is 5.1e-6 of the residual. The test asserts the weaker `< 0.1x` bound. The outlier is built by putting a large value in a column whose fitted spread is below
the step, i.e. a column v10 does not code: that is the failure mode this patch targets.

`python -m pytest -p no:cacheprovider -q kvhack/tests` on this tree: **172 passed** (143 pre-existing + 29 new), about
40 s CPU. The 29 new tests cover: zero-patch equality with v10 (fields, bytes, reconstruction), the cap and median
rules, a known high-error slot, tail exclusion, 4-bit round trip, `torch.save` round trip, the measured byte
increase, and 16 malformed-metadata cases plus config guards.

## Memory bound (not measured on GPU)

Let `C = round(KVH_PATCH_FRAC * 2 * L * H * nbody)` and `dv = d` (head unit). Beyond v10's own temporaries the
encoder keeps:

- all candidate scores as float32: at most `2 * L * H * nbody * 4` bytes;
- the running top-`C` pool: `C * (4*dv + 16)` bytes (fp32 residual + float64 score + int64 index);
- one transient `[nrow, dv]` float32 residual per block, the same size as the `y` v10 already holds;
- during a pool merge, the concatenation (at most `2C` rows) and the new top-`C` briefly coexist, so budget about
  `3C` for that step.

The decoder holds the dequantised patch (`P * 4 * dv` bytes) plus one copy per block it touches, about `2x` that.

For Qwen3-8B, `L=36, H=8, nbody=16256, dv=128`: scores 35.7 MiB, pool 47.2 MiB at frac 0.01 (C=93635) and 94.3 MiB
at frac 0.02 (C=187269), transient 63.5 MiB. At `KVH_PATCH_FRAC=1` the pool becomes the whole body cache, so this
prototype is only reasonable for a small fraction. These are derived sizes, not GPU measurements; peak memory was
not profiled.

## What is not shown

- No quality point (P), no RULER item, no ratio and no 150x claim. The contest ratio needs real bytes on the
  Qwen3-8B items; this note has neither.
- No GPU run, no compress/decompress timing, no peak-memory measurement.
- The median gate with `KVH_PATCH_MEDIAN=12` is a guess. On random residuals almost nothing passes it; on the
  synthetic outlier one row does. Whether real v10 residuals have enough heavy tail for 12 to select a useful set is
  unknown until a CPU/GPU run on real items.
- The packing has not been reviewed by anyone else. It is two nibbles per byte with an `+8` offset, and the
  encoder/decoder consistency is only checked by the unit tests and the `patch_quant` bound, not by a second pair of
  eyes.
- A patched row still costs `dv/2 + 6` bytes; at `dv=128` that is 70 bytes per row, which at 150x may be too much
  per rescue. The prototype does not decide the trade-off, it only makes it measurable.
- One fp16 maxabs/7 scale over the full `dv` bounds the patch's own error by `dv * maxabs^2 / 196` while the
  original row error is at least `maxabs^2`, so the patch cannot worsen a row while `dv < 196` (Qwen3 has
  `dv=128`, ratio 0.65). A wider head would need per-group scales or a sparser code.

## Next checks before any GPU job

1. Review the pack/unpack and the index format (a second person).
2. Run on one real 4k item on CPU, log `patch_rows`, `patch_bytes`, `patch_residual_rel` and the fraction of
   residual energy the patch removes, then choose `KVH_PATCH_FRAC`/`KVH_PATCH_MEDIAN` from that distribution.
3. Only then preregister a GPU arm with the patch bytes included in the ratio; do not compare it to a no-patch ratio
   without the added bytes.
