# c09: a 4-bit residual patch for v10's worst coded rows (CPU prototype)

Criteria: CPU only; no GPU preregistered

Status: prototype delivered and unit-tested on CPU. No GPU run, no RULER item, no official score and no ratio
measurement was made for this note. It does not claim 150x, nor any quality point. The bytes below are small
synthetic-fixture sizes and the memory numbers are a synthetic CPU profile, not the contest metric.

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

### Two-pass encoder (review F2)

The first version kept a top-C pool of residuals and merged it block by block, so the peak held the old pool, the
new block rows, a `2C` concatenation and the new `C` gather at once. That is gone:

- **Pass 1** (the v10 loop) keeps only one preallocated `float32` score per possible coded body slot
  (`2 * L * H * nbody` is an exact upper bound), per-block candidate counts and per-block symbol offsets. No
  residual, no pool, no per-block score list and no repeated `torch.cat` of pool tuples.
- **After the loop**: one `torch.median`, one global `torch.topk(cap)`, then `searchsorted` maps each global
  candidate index to its block and local row. A selected row's `yhat` is rebuilt from **the same symbol stream the
  decoder will decode** (`sym`), not from a second GEMM; `y` is recomputed only for those rows (gathered K/V, inverse
  RoPE, the stored fp32 mu/s). So encoder/decoder consistency does not depend on a subset GEMM matching the full-block
  GEMM bit for bit. Residuals are written once into a preallocated `[P, dv]` buffer.
- `patch_quant` and the rounding-bound check run in `PATCH_CHUNK = 2048` row chunks (an even number of nibbles each),
  so no full `[P, dv]` temporary is created more than once. The score buffer and the fp32 mu/s are deleted before the
  rANS encode.

## Storage format (fixed)

`obj["patch"] = {"idx": int32 [P], "q": uint8 [(P*dv + 1)//2], "scale": float16 [P]}`

- `idx = (layer * 2 + kind) * 2**20 + coded_row`, `kind` 0 = K and 1 = V, `coded_row` is the row index inside that
  block's `layout` row axis. `idx` is nonnegative, strictly ascending and unique; `layer < L`, `coded_row < nrow`.
- `q` holds two nibbles per byte, low nibble first, in row-major order. A code is `round(r / scale)` clamped to
  `[-7, 7]`, stored as `code + 8` (zero residual is nibble 8). When `P*dv` is odd the final high nibble is padding
  and the encoder writes **zero** there (`_pack4` pads with zeros); the decoder rejects a nonzero padding nibble.
- `scale` is the fp16 `maxabs(r) / 7` of that row, rounded **up** when needed (see F1). `patch_quant` rebuilds the
  row through the stored fp16 scale and the stored bytes (`patch_dequant`) and refuses a result outside the bound;
  the encoder never uses its pre-rounding floats, so both processes add identical values.

Byte formula per patched row: `dv/2` packed bytes + 2 scale bytes + 4 index bytes. The three tensors also carry the
usual `torch.save`/zip per-tensor overhead (measured below). All of it is inside the saved object, so the harness's
`nbytes` already counts it.

## Decoder

`_read_patch` fails closed on every field: key set, dtype/dim, non-empty, `scale` finite and nonnegative, `q` length
`(P*dv+1)//2`, the padding nibble, every used nibble in `1..15`, `P <= cap`, `idx` nonnegative/ascending/unique,
block in `[0, 2L)`, row inside that block, and the row must be a coded body row of the same layout. A patch present
with `KVH_PATCH_FRAC=0` at the decoder, or a decoder with a smaller cap than the encoder's, raises instead of
silently dropping residuals. The residual is added to `y` before the inverse basis, `mu/s` and RoPE, exactly where
the encoder measured it. `decompress` never touches a model, the original KV, queries or the network.

Since `idx` is sorted, each block's rows are one contiguous segment; the decoder returns views
(`residual[a:b]`) instead of making one copy per block.

## F1: the fp16 scale has to cover maxabs after rounding

**Counterexample** (review): `patch_quant(torch.full((1, 16), 1.0066891036331072e-6), 16)` raised
`ValueError: 4-bit patch residual exceeded its rounding bound`.

**Root cause.** `scale = fp16(maxabs / 7)` uses round-to-nearest. At `maxabs = 1.0066891e-6`, `maxabs/7 = 1.438e-7`
lies between 2 and 3 fp16 subnormals (step `2^-24 = 5.96e-8`) and rounds **down** to `1.192e-7` (17% low). Then
`7 * scale = 8.345e-7 < maxabs`, the largest code is clamped from 8 to 7, and the error is
`1.0066891e-6 - 8.345e-7 = 1.72e-7`. The old bound was `scale/2 + 1e-7 = 1.60e-7`, so the assertion fired. The
fixed `1e-7` was hiding the real problem: a nonzero residual was not representable by its 4-bit code.

**Fix.** After the fp16 cast, while `maxabs > 0 and 7 * scale < maxabs`, bump the scale by one representable fp16
step (`_next_half`, which also turns a rounded-to-zero scale into the smallest subnormal). One ulp is enough because
round-to-nearest is at most half an ulp low; a second iteration only guards subnormals. A residual larger than
`7 * 65504` is rejected explicitly (it cannot have a finite fp16 scale). The bound is now `scale * (0.5 + 1e-6)`,
a relative term for one float32 division, with no absolute fudge; the assertion is kept.

**Regression.** Tests cover the exact counterexample, log-spaced `maxabs` from `1e-12` to `1`, NaN/±Inf rejection,
and a full compress whose target body row has `y ≈ 1.0039e-6` (the pre-fix module raises the same error on that
fixture; the fixed module stores the patch). Subnormal inputs round-trip through the stored fp16 scale: values below
the smallest code step legitimately rebuild as 0, and that is inside the bound.

## F2: memory, measured

### Live bound (derived)

Let `C = round(KVH_PATCH_FRAC * 2 * L * H * nbody)`, `P <= C`, `dv = d` (head unit). Beyond v10's own tensors:

| buffer | bytes |
|---|---:|
| candidate scores (one preallocated buffer, freed before the encode) | `2 * L * H * nbody * 4` |
| global top-`C` values + indices | `C * 12` |
| residuals `res` | `P * 4 * dv` |
| dequantised rebuild `again` (inside `patch_quant`) | `P * 4 * dv` |
| packed codes `q` | `P * dv / 2` |
| `idx` (int64 while building, int32 stored) | `P * 8` |
| fp32 `mu/s` per layer | `2 * L * 2 * H * d * 4` |
| chunk temporaries (`PATCH_CHUNK` rows, ~8 tensors) | `~8 * 2048 * dv * 4` |

At Qwen3-8B 16k, `L=36, H=8, nbody=16380, dv=128`, frac 0.01 (`C=P=94349`): scores **35.9912 MiB**, topk 1.0797,
res 46.0688, again 46.0688, q 5.7585, idx 0.7198, mu/s **0.5625**, chunks ~8. This table is **about 144.2 MiB**,
not the claimed peak and not all of compressor memory.

**Errata after independent review:** the earlier `nbody=16256/C=93635` values were inconsistent, mu/s was wrong, and
`res[order]` adds another **46.0688 MiB** before `res` is released. The second pass also holds per-block `y`, `yhat`,
`r` and `_patch_rows` output (each independently up to `nrow * dv * 4` bytes for that block), plus index/block/chunk
views. These live ranges overlap and cannot be reduced to the score pool or the 148 MiB figure. A conservative
pre-GPU accounting must include all of them; the only actual safety check is a bounded smoke with per-arm device
peak-recorded values. The score buffer is deleted before the rANS encode.

### Synthetic Qwen-shaped 16k profile (CPU, no model, no GPU)

Shapes `L=36, H=8, d=128, n=16384`, config `KVH_KEEP=0.2, KVH_STEP_K=1.6, KVH_STEP_V=2.0, KVH_TAILSTEP=0.5,
KVH_ROWNORM=0, KVH_PATCH_MEDIAN=0.5`; random bf16 KV and random scores (not model activations). `SINK=4, TAIL=128`.
Tools: `/proc/self/status` `VmRSS`/`VmHWM`, a 20 ms sampler thread, `resource.getrusage(RUSAGE_SELF).ru_maxrss`
(KiB), and phase marks made by wrapping `_build_patch`, `_patch_rows`, `patch_quant` and `tcoder.encode`. Torch CPU
has no allocator-stats API (the CUDA one is not used), so RSS is the allocator signal; glibc arena behaviour is part
of the number and is reported separately below.

Command (the scratch script is reproduced at the end of this note):

```
MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=0 PROF_N=16384 PROF_FRAC=0.01 PROF_MEDIAN=0.5 \
  uv run --frozen python kvhack/profile_patch.py
```

| phase (KiB, GiB) | frac 0 | frac 0.01 |
|---|---:|---:|
| inputs RSS | 2,621,320 (2.500) | 2,624,960 (2.503) |
| end of pass 1 (`encode:enter`) | 4,368,060 (4.166) | 4,404,244 (4.200) |
| peak inside `_build_patch` (VmHWM) | — | 4,541,524 (4.331) |
| `encode:exit` RSS | 4,633,932 (4.419) | 4,656,292 (4.441) |
| **process peak VmHWM** | **5,633,476 (5.372)** | **5,655,640 (5.394)** |
| rows patched | 0 | 94,349 (cap 94,349) |
| candidates / median | — | 1,813,248 / 39.36 |
| `torch.save` bytes | 41,892,811 | 48,497,989 |
| wall time | 41.4 s | 47.0 s |

- The patch phase's own peak is 4.331 GiB, **134 MiB above the end of pass 1** (4.200 GiB), close to the 148 MiB
  live bound.
- The process peak is the rANS encode (5.37–5.39 GiB), not the patch; the measured **process-peak delta is
  22,164 KiB = 21.6 MiB**. The patch's buffers fit into pages freed by pass 1 and the score buffer is gone before
  the encode. This is the number to use for "does adding the patch raise the 16k CPU peak", not the pool size.
- Bytes: 48,497,989 − 41,892,811 = 6,605,178 B for 94,349 rows; tensor floor
  `94,349 * (64 + 2 + 4) = 6,604,430` B, so 748 B of `torch.save` overhead.
- The same profile at `n=4096` (frac 0.01, cap 23,570) gives 1.565 GiB → 1.582 GiB, +18.3 MiB.
- Default glibc arenas are not stable enough to quote as a bound: at `n=4096` the same two runs peak at 2.279 GiB
  and 2.871 GiB (+606 MiB) with no change in the patch's live footprint; at `n=16384` the default-malloc patch run
  peaked at 5.327 GiB (33.2 s), i.e. within the frac-0 figure. The controlled-malloc pair above is the reproducible
  measurement; the default-malloc delta at 4k is an allocator effect, not a patch buffer.

The profiling script (run from `kvhack/profile_patch.py`, then deleted; copy this block back to repeat):

```python
import io, json, os, resource, sys, tempfile, threading, time
from pathlib import Path
import torch
sys.path.insert(0, "kvhack"); sys.path.insert(0, "kvhack/solutions")
import solutions.v14_patch as v14

n = int(os.environ.get("PROF_N", "4096")); frac = float(os.environ.get("PROF_FRAC", "0.01"))
median = os.environ.get("PROF_MEDIAN", "0.5"); L, H, d = 36, 8, 128

def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"): return int(line.split()[1])

def hwm():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"): return int(line.split()[1])

d0 = Path(tempfile.mkdtemp()); g = torch.Generator().manual_seed(0)
torch.save(dict(w=torch.randn(L, H, 64, generator=g) * 0.1, b=torch.randn(L, H, generator=g) * 0.1,
                q=torch.randint(-127, 127, (L, 2, H, d, d), dtype=torch.int8, generator=g),
                scale=torch.rand(L, 2, H, d, generator=g) * 0.01 + 1e-4,
                var=torch.linspace(2.0, 0.05, d).repeat(L, 2, H, 1), unit="head"), d0 / "assets.pt")
os.environ.update(KVH_ASSETS=str(d0 / "assets.pt"), KVH_KEEP="0.2", KVH_STEP_K="1.6", KVH_STEP_V="2.0",
                  KVH_TAILSTEP="0.5", KVH_ROWNORM="0", KVH_PATCH_FRAC=str(frac), KVH_PATCH_MEDIAN=median)
comp = v14.KVCompressor(None, None)
comp.seen = {l: torch.randn(H, n, generator=g) for l in range(L)}
kv = [(torch.randn(1, H, n, d, generator=g).bfloat16(),
       torch.randn(1, H, n, d, generator=g).bfloat16()) for _ in range(L)]
peak, stop = [0], [False]

def sampler():
    while not stop[0]:
        peak[0] = max(peak[0], rss()); time.sleep(0.02)

th = threading.Thread(target=sampler, daemon=True); th.start()
marks, t0 = [], time.time()

def mark(name): marks.append((name, rss(), hwm(), round(time.time() - t0, 2)))

mark("inputs")
for name in ("_build_patch", "_patch_rows"):
    orig = getattr(comp, name)
    def wrap(*a, _o=orig, _n=name, **k):
        mark(_n + ":enter"); r = _o(*a, **k); mark(_n + ":exit"); return r
    setattr(comp, name, wrap)
orig_q, orig_enc = v14.patch_quant, v14.tcoder.encode

def qwrap(*a, **k):
    mark("patch_quant:enter"); r = orig_q(*a, **k); mark("patch_quant:exit"); return r

def encwrap(*a, **k):
    mark("encode:enter"); r = orig_enc(*a, **k); mark("encode:exit"); return r

v14.patch_quant, v14.tcoder.encode = qwrap, encwrap
obj = comp.compress(kv, None, {}); mark("compress done")
buf = io.BytesIO(); torch.save(obj, buf); mark("torch.save done")
stop[0] = True; th.join()
print(json.dumps(dict(n=n, frac=frac, rows=int(obj["patch"]["idx"].numel()) if "patch" in obj else 0,
                      stats=comp._patch_stats, saved_bytes=buf.tell(), baseline_rss_kib=marks[0][1],
                      peak_sampled_kib=peak[0], hwm_kib=hwm(),
                      maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      seconds=round(time.time() - t0, 1), marks=marks), indent=1))
```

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

The same fixture with one constructed outlier (score about 10^5 x the 7.18 median) stores one row; that slot's
squared error drops from 9.9e5 to 5.6 (5.6e-6 of the no-patch error, 5.6e-6 of the slot's own energy) and the 4-bit
residual energy left is 5.1e-6 of the residual. The test asserts the weaker `< 0.1x` bound. The outlier is built by
putting a large value in a column whose fitted spread is below the step, i.e. a column v10 does not code: that is the
failure mode this patch targets.

`python -m pytest -p no:cacheprovider -q kvhack/tests` on this tree: **178 passed** (143 pre-existing + 35 new),
about 40 s CPU. The 35 new tests cover: zero-patch equality with v10 (fields, bytes, reconstruction), the cap and
median rules, a known high-error slot, tail exclusion, 4-bit round trip, `torch.save` round trip, the measured byte
increase, 16 malformed-metadata cases, config guards, the F1 counterexample and log-spaced tiny residuals, a
full-compress tiny-residual regression, and the F3 odd-`dv` padding/chunk checks.

## What is not shown

- No quality point (P), no RULER item, no ratio and no 150x claim. The contest ratio needs real bytes on the
  Qwen3-8B items; this note has neither.
- No GPU run, no GPU timing, no GPU peak-memory measurement. The 16k profile is CPU and uses random KV, not model
  activations; its absolute RSS is a property of that synthetic input.
- The median gate with `KVH_PATCH_MEDIAN=12` is a guess. On random residuals almost nothing passes it; on the
  synthetic outlier one row does. Whether real v10 residuals have enough heavy tail for 12 to select a useful set is
  unknown until a run on real items.
- The packing, the two-pass selection and the F1 scale bump have not been reviewed by anyone else. The tests and the
  bound check are the only evidence.
- A patched row still costs `dv/2 + 6` bytes; at `dv=128` that is 70 bytes per row, which at 150x may be too much
  per rescue. The prototype does not decide the trade-off, it only makes it measurable.
- One fp16 maxabs/7 scale over the full `dv` bounds the patch's own error by `dv * maxabs^2 / 196` while the
  original row error is at least `maxabs^2`, so the patch cannot worsen a row while `dv < 196` (Qwen3 has
  `dv=128`, ratio 0.65). A wider head would need per-group scales or a sparser code.
- The 16k profile's controlled-malloc peak delta (21.6 MiB) is smaller than the live bound (148 MiB) because the
  patch phase stays below v10's rANS encode peak; it must not be quoted as "the patch only uses 22 MiB".

## Next checks before any GPU job

1. Review the pack/unpack, the index format, the F1 scale bump and the two-pass selection (a second person).
2. Run on one real 4k item on CPU, log `patch_rows`, `patch_bytes`, `patch_residual_rel` and the fraction of
   residual energy the patch removes, then choose `KVH_PATCH_FRAC`/`KVH_PATCH_MEDIAN` from that distribution.
3. Only then preregister a GPU arm with the patch bytes included in the ratio, and measure the GPU peak; do not
   compare it to a no-patch ratio without the added bytes.
