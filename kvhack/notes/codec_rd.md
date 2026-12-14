# Which KV codec wins at equal bytes? (CPU screen, Qwen3-0.6B stand-in)

Question: at the same `torch.save` bytes, does any codec clearly beat the current one
(`solutions/v5.py`: per-head mean removal + Hadamard + Lloyd-Max K/V with a per-row RMS + zlib Huffman), enough to
be worth a Qwen3-8B run?

Answer: yes, one, and it is not a new quantiser — it is the **entropy coder**. Replacing the Huffman-only deflate
with raw LZMA2 on the same packed symbol streams removes 5.1 % of the bytes on average (0.1–15.6 % per item) with
bit-identical codes, so quality is unchanged. Everything else loses at equal bytes.

## Setup
- Model `Qwen/Qwen3-0.6B`, fp32 on CPU (2 threads): same 8 KV heads and head_dim 128 as Qwen3-8B, 28 instead of 36
  layers. **Screening only**: the error and the ranking transfer, the absolute ratio does not.
- Data: `simonjegou/ruler` 4096 split, one item per task for `niah_multikey_3`, `vt`, `cwe`, `qa_1`, harness rule
  (`Random(f"{seed}-4096-{task}")`, `skip=0`, `per_task=1`); contexts 3902 / 3801 / 5320 / 2184 tokens.
- Pipeline (`kvhack/tools/codec_rd.py`, stage `kv`): prefill chat prefix + context (harness agnostic layout) →
  v5 reconstruction score per slot → rank inside each layer, keep the top 20 % as two tiers (5 % at the tier-1
  width, 15 % at tier-2, sink 4 and last 16 tokens forced in) → question + template tail through the
  **uncompressed** cache gives the real follow-up queries (43–104 per item) → dump kept K (post- and pre-RoPE), V,
  queries, exact reference output.
- Metric: per query head the attention output over the **kept** keys (exact K/V = reference) versus the decoded
  one; relative L2 error averaged over queries and heads per layer, then over layers ("mean"), plus the worst
  layer. Kept keys are a set, so no codec stores positions (attention is order-invariant) — except the pre-RoPE
  one, which needs them for RoPE and pays 114 KB for a 4096-token context. CPU simplifications shared by every
  codec: the reconstruction log-sum-exp normalises over the cache keys only, and every second reconstruction
  query is scored.
- Bytes are `len(torch.save(payload, BytesIO()))`; decode sees only the payload plus the fixed kept set, a constant
  shared by all codecs (v5 also stores only per-head counts, ≈2 KB), so it is excluded everywhere.
- Codecs: `cur` (v5), `tq` (TurboQuant-style: random Haar rotation, no centring, per-vector norm scale, Lloyd-Max,
  reconstruction scaled by 1/√E[λ²] to keep the expected norm), `kvq` (KVQuant-style: K quantised **before** RoPE
  with one symmetric scale per (head, dim), V after RoPE, positions stored), `pca` (per-head PCA on the kept rows,
  fp16 basis stored, bits per component by variance, unit-variance components so no per-row scale), `ent` (v5
  quantiser, LZMA2 instead of Huffman), `rms8` (v5 with the row RMS as an 8-bit log2 code).

## Results
At the tier-2 width 4 bits (tier 1 is 8 bits), bytes relative to `cur` and error mean/worst-layer, per item:

| codec | cwe | niah_multikey_3 | qa_1 | vt | mean err | mean bytes |
|---|---|---|---|---|---|---|
| cur  | 1.000 · 0.0567/0.269 | 1.000 · 0.0540/0.283 | 1.000 · 0.0703/0.309 | 1.000 · 0.0412/0.200 | 0.0556 | 1.000 |
| ent  | 0.977 · 0.0567/0.269 | 0.976 · 0.0540/0.283 | 0.999 · 0.0703/0.309 | 0.844 · 0.0412/0.200 | 0.0556 | **0.949** |
| rms8 | 0.990 · 0.0578/0.294 | 0.991 · 0.0535/0.260 | 0.991 · 0.0694/0.283 | 0.991 · 0.0404/0.183 | 0.0553 | 0.991 |
| kvq  | 0.895 · 0.0757/0.144 | 0.915 · 0.0711/0.116 | 0.905 · 0.0910/0.165 | 0.932 · 0.0566/0.087 | 0.0612 | 0.912 |
| tq   | 0.993 · 0.1455/1.524 | 0.992 · 0.1389/1.407 | 0.989 · 0.1708/1.586 | 0.991 · 0.1167/1.429 | 0.1355 | 0.991 |
| pca  | 1.345 · 0.2627/0.598 | 1.507 · 0.2513/0.634 | 1.985 · 0.2419/0.460 | 1.528 · 0.2114/0.555 | — | 1.591 |

`ent` and `cur` have identical errors (LZMA2 is lossless on the same codes); the byte column is the result.
Absolute size of `cur` at 8/4: 37.6 / 27.7 / 15.6 / 26.9 MB = 15.7–16.6× smaller than the bf16 cache.

Same bytes: the tier-2 width is swept over 2/3/4/5 bits per codec and the error is interpolated log-log to `cur`'s
8/4 byte count; n/a = the codec's smallest configuration is already above that count. ¹ = the 5-bit point
(0.995× the target) stands in for the interpolation.

| codec | cwe | niah | qa_1 | vt | mean |
|---|---|---|---|---|---|
| cur | 0.0567 | 0.0540 | 0.0703 | 0.0412 | 0.0556 |
| ent | 0.0519 | 0.0501 | 0.0701 | 0.0274¹ | **0.0499** (−10 %) |
| rms8 | 0.0558 | 0.0520 | 0.0670 | 0.0394 | 0.0536 (−3.6 %) |
| kvq | 0.0601 | 0.0623 | 0.0718 | 0.0507 | 0.0612 (+10 %) |
| tq | 0.1396 | 0.1311 | 0.1603 | 0.1110 | 0.1355 (+144 %) |
| pca | n/a | n/a | n/a | n/a | needs 1.35–1.99× the bytes even at 2 bits |

K and V separately (`cur` at 8/4): K-only 0.042 / 0.035 / 0.055 / 0.026, V-only 0.029 / 0.031 / 0.033 / 0.025.
K dominates, and that is where centring pays: `tq` (no centring) has K-only 0.142 on `cwe` versus 0.042.

Readings:

- **Entropy coding is the win.** Huffman-only codes one byte at a time and leaves 34 % on the table (one 4-bit
  stream: 337 677 B Huffman, 282 876 B deflate, 222 910 B raw LZMA2), and the gain is largest where the symbols
  are most skewed (`vt`: −15.6 %). Free: same codes, same decode, standard library only.
- **`rms8` is a small, safe second win** (−0.9 % bytes, error unchanged). `pca` cannot pay for its basis at this
  scale (a 128×128 fp16 basis per head per tensor is 39–94 % of the payload) and its intrinsic error is no better
  than `cur` even ignoring it.
- **`kvq` is cheaper but worse**: per-(head, dim) scales cost 4 KB per layer instead of 26 KB of per-row RMS
  (−9 % bytes), but 4-bit pre-RoPE K and post-RoPE V lose more than that saves at matched bytes.
- The worst-layer column is unstable: when a layer's attention output nearly cancels, a small quantisation noise
  gives a huge relative error (`tq`'s 1.4–1.6 is that, not a collapse). Ranking uses the mean.
- Caveats: 0.6B stand-in, one item per task, CPU fp32 attention, 0.6B keep set, equal K/V widths (the deployed v5
  point is K3/V2: the same curve at fewer bytes). Not a leaderboard prediction.

## What to try on Qwen3-8B
1. **LZMA2 instead of Huffman-only zlib** on the existing packed symbol streams: −5.1 % bytes on average
   (−0.1 % on `qa_1`, −15.6 % on `vt`) at identical quality. Pure encoder/decoder change, no new hyper-parameter,
   and the only candidate that cannot cost quality.
2. **8-bit log2 RMS** for the row scale: −0.9 % bytes at the same error. Combined with 1: ~−6 % at equal quality.
   Both are cheap to verify on the real model; neither needs a new keep-set or scoring study.

## Rerun
```bash
uv sync --frozen
# model stage, ~4 min for these four items (CPU, 2 threads)
OMP_NUM_THREADS=2 nice -n 10 uv run --with pyarrow python kvhack/tools/codec_rd.py \
  --stage kv --tasks niah_multikey_3,vt,cwe,qa_1 --per-task 1 --skip 0 --seed kvh --keep 0.20
# codec stage, ~8 min (lzma on every stream), writes .runs/codec_rd/report.json
OMP_NUM_THREADS=2 nice -n 10 uv run --with pyarrow python kvhack/tools/codec_rd.py \
  --stage analyze --configs 8:2,8:3,8:4,8:5 --out .runs/codec_rd/report.json
```

`--only cur,ent`, `--items N`, `--qstride` limit the run, `--force` re-runs the model stage; the dump is cached in
`.runs/codec_rd/kv/`, so the codec stage repeats without the model.
