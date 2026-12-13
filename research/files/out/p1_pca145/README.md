# p1_pca145 — key-heavy all-position cross-layer PCA (the parent)

Two files, as the judge wants them: `compress.py` (class `KVCompressor(model, tok)`, `compress()` / `decompress()`) and
`assets.pt`. Method unchanged from Ivan's #164/#169 arm `pcak983`; what is new is the storage (an int8 basis, so the
assets fit the 100 MiB limit) and a basis refitted here on public text only.

## What it does

- Layers 0-17 and 18-35 are two blocks. Per block and kind (K, V) a token's `18 x 8 x 128 = 18432` dims are
  concatenated; K is de-RoPEd first and re-RoPEd on decompress at positions 0..n-1.
- Each (layer, head) slice is standardised by a fixed shift / rms, centred by the fitted mean, projected onto the top-r
  principal components of the standardised covariance.
- Coefficients are rounded at one uniform step f and entropy-coded with the repo's rANS coder (`tcoder`, one adaptive
  12-bit table per component; a component whose range exceeds 127 steps is split into hi + 6-bit lo).
- Token 0 (the attention sink) is stored exactly in bf16. **No token is dropped and no mask is used.**
- `decompress()` runs no model and reads no weights: basis . coefficients + mean, un-standardise, re-RoPE.

## Config (this frozen file)

| | value |
|---|---|
| coded ranks per block | K 1024, V 512 (3072 directions of 18432) |
| rate point | 983 B/token -> f = 1.7763689040809334 |
| stored basis | K 1280, V 768 columns, int8 + one fp32 scale per column |
| assets.pt | 76,405,069 B = 72.87 MiB (< 104,857,600 B) |

`assets.pt` also carries the step table solved on held-out public documents:
`{"983": 1.7763689, "819": 2.4501181, "700": 3.1035706}` with `step_ranks {"rk": 1024, "rv": 512}`.
The same frozen `compress.py` serves all three points, no repack:

```bash
KVH_PCA_TARGET=819 python ...      # 819 B/token (~180x), same file, same assets
KVH_PCA_RK=1280 KVH_PCA_RV=768 ... # use the wider stored basis
KVH_PCA_F=0.14 ...                 # force a raw step (diagnostic, near-lossless)
```

Defaults, with no environment set: `TARGET="983"`, `RK=1024`, `RV=512`.

## Measured (nano4, 1x H200 143 GB, torch 2.14.1, Qwen3-8B revision b968826d)

`kvhack/harness.py`, question-agnostic protocol, prefill -> compress -> `torch.save` -> `torch.load` -> decompress ->
greedy decode. Identity baseline on the same items.

| set | items | identity | candidate | P | ratio | max total | max compress | max decompress | peak |
|---|---|---|---|---|---|---|---|---|---|
| niah_single_1 at 4k / 8k / 16k | 3 | 3.00 | 3.00 | 100.0 | 162.58 | 4.0 s | 1.3 s | 1.0 s | 20.8 GB |
| RULER 16k, 13 tasks, skip 8 | 13 | 13.00 | 9.70 | **74.62** | 152.58 | 8.9 s | 1.6 s | 1.4 s | 22.7 GB |

Per item at 16k: ratio 145.6-166.7, bytes 13.0-21.1 MB for n = 13.5k-21.0k tokens.

Losses (4 of 13, all one item each): `niah_multikey_2` (wrong key), `niah_multikey_3` (answer not found),
`qa_1` (wrong entity), `cwe` (7 of 10 words). Everything else 1.00.

**The 74.62 is not comparable to Ivan's 99.2.** His panel50 RULER is 7 items at 4k + 17 at 8k and **no 16k item at
all**; this table is 13 items all at 16k. Ivan never measured this family at 16k. The cheapest discriminator is one
job: the same 13 items at a near-lossless step (`KVH_PCA_F=0.14`, the `pckvfine` diagnostic of #169). If P jumps to
100 the rate point is the cause; if it stays near 75 the basis is.

## Provenance

- Fit text (public only, never RULER/LongBench/MRCR): `Salesforce/wikitext` wikitext-103-raw-v1 train shard 1 (26
  docs), `HuggingFaceFW/fineweb-edu` CC-MAIN-2013-20 (20), `HuggingFaceH4/ultrachat_200k` train_gen (10); 8192 tokens
  per document with the harness's chat prefix; tokens 0..3 skipped; 50 documents = 409,400 tokens, 2 per source held
  out. Same pinned shards as `kvhack/tools/fit_basis.py`.
- Covariance in fp32 on GPU, one (block, kind) at a time, eigh on 18432^2.
- Energy at r: K block1 0.9027@1024, V block1 0.6330@512; int8 basis relative error 2.2e-2 (K), 1.4e-2 (V).
- Held-out coded relative error at 983 B/token: K 0.120, V 0.0845.
- Built by `kvhack/tools/p1_fit.py` (fit, step solve) and `kvhack/tools/p1_pack.py` (freeze); runner
  `kvhack/tools/p1_all.sh`. Branch `search/p1-pca145`, from `origin/research/ivan-sink`.

## Sibling: `out/p1_pca145_b3/`

The same assets, packed with the header at rk 1280 / rv 768 and f = 1.1369 (about 1219 B/token): RULER 16k P **99.23**
at **97.67x** on the same 13 items, one loss (`cwe` 0.90). Neither more K rank alone (P 82.31 at 139.18x) nor a finer
step alone (P 75.38 at 122.60x) gets there; V rank 768 *and* the finer step together do. This is the file that goes to
the 129-item panel.

## Known limits

- RULER 16k P 74.62 (13 items, one per task) — the open risk, and the reason the family was never packaged before.
- Nothing is measured on LongBench or MRCR here; #164 measured LongBench 88 and official-grade MRCR 50.7 at this rate
  point with a LongBench/MRCR-fitted basis.
- Peak 22.7 GB: fits a 32 GB card, but not next to a co-tenant. The fit job OOMed once on a shared H200.
