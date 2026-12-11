# v10 handover: KVzap per-head selection + fixed per-head KLT + rANS

Branch `research/lowrank`. Issues: #40 (joint low-rank, dead), #41 (v10, every START and RESULT). Written 2026-12-11.
Nothing here has a P table yet. The P job below was prepared and dry-run, never launched.

## What v10 does
Per item: KVzap-Linear scores every (layer, head, token) slot during prefill and the top `KVH_KEEP` fraction is kept
(one global budget; first 4 tokens and last 128 always kept). A kept key loses RoPE, keys and values are centered and
scaled per head, multiplied by a fixed orthogonal 128x128 basis per (layer, K or V, head), rounded at a uniform step
(`KVH_STEP_K`, `KVH_STEP_V`; the last 128 tokens use `KVH_TAILSTEP` = half the step), and the integers go through a
torch rANS coder with one frequency table per half-octave of (fixed spread / step). The first 4 tokens use v8's 4-bit
row quantiser. Decompress needs only the saved object and assets.pt.

## Files (all under kvhack/)
- `solutions/v10.py` the codec; `solutions/tcoder.py` the rANS coder it imports.
- `tools/pack_v10.py` makes the two submission files: one `compress.py` (coder inlined, every `KVH_*` baked in) and
  `assets.pt` (KVzap weights + int8 bases, re-orthonormalised by QR in `__init__`; 77 MiB for the per-layer basis,
  about 14 MiB for the per-head one).
- `tools/klt_probe.py`, `tools/probe_klt.sh` fit the bases on generic text and measure bits per value, no generation.
- `tools/v10_p1.sh` the P-table job. `tools/sens.py` per-layer sensitivity: **written, never run**.
- `tools/fit_basis.py`, `tools/gate_lr0.sh`, `solutions/lr0.py` belong to the dead joint low-rank gate (#40).
- Tests: `tests/test_v10.py`, `test_pack_v10.py`, `test_tcoder.py`, `test_lr0.py` (CPU, seconds).

## Measured so far (details in #41)
| what | result |
|---|---|
| K3/V2 + Huffman, bits per value | K 2.95, V 2.04 |
| per-head KLT at K3/V2's squared error | K 1.46-1.53, V 1.73-1.76 (-35 %) |
| per-layer 1024-dim KLT at the same error | K 1.04, V 1.27-1.33 (-53 %), but see next row |
| token-level eviction per layer, near-lossless steps, keep 0.20 | P 63.9 on 23 RULER items where cand_v8g200t128 has 100: dead |
| per-head keep 0.20, steps 0.5 / 0.7 | 31.6x, P 100, on 11 RULER 4k items only |
| joint K+V 256-dim basis per head | -6.8 % bits, under the 10 % bar, not built |
| heads keeping a (layer, token) pair at keep 0.20 | 0 or 1 head in 61 % of pairs, so no cross-head prediction |
| time, per-head path, five runs sharing one H200 | compress up to 24 s, decompress 18 s; alone it is untimed |

Steps 0.5 / 0.7 make a squared error about 4 times below K3/V2's (K 0.006 against 0.02, V 0.027 against 0.106,
relative to the raw energy). Steps near 1.0 / 1.4 should match K3/V2's error; that estimate is arithmetic, not measured.

## Rebuilding the fixed parameters from scratch
Two files are needed in one directory, called the store (`KVH_STORE`; under `./x gpu` it defaults to
`$XDG_CACHE_HOME/kvh-lowrank`). They are not in the repo and exist only in the first author's cluster cache.
1. `assets_kvzap.pt`: `python tools/make_kvzap_assets.py $KVH_STORE/assets_kvzap.pt`
   (nvidia/KVzap-linear-Qwen3-8B @ bfb0a917, 4.7 MB, Apache-2.0, seconds, no GPU).
2. `klt_v1.pt`: `bash kvhack/tools/probe_klt.sh` from the repo root. It builds the bench2 and MRCR dev files, fits on 60
   segments of 4k-16k tokens (wikitext-103 @ b08601e0, fineweb-edu @ 87f09149, ultrachat_200k @ 8049631c, pinned in
   `tools/fit_basis.py`; seed 0) and prints the bytes table. It downloads one 2.4 GB fineweb-edu shard. On one H200:
   about 5.5 minutes, 5.6 SU. Peak GPU memory was not recorded; it holds the model, one 16k cache and
   73 float64 1024x1024 covariances, so it should fit in 24 GB, untested.
   `./x gpu --gpus 1 --time 00:12:00 --pull <dir> -- bash kvhack/tools/probe_klt.sh`
The bases are fitted on generic public text only. Do not fit them on RULER, MRCR or LongBench items.

## Running the P job
Cluster (20 runs, 4 GPUs; about 55-60 SU, the per-job cap is 60):
`./x gpu --gpus 4 --time 00:15:00 --pull <dir> -- bash kvhack/tools/v10_p1.sh`
First look on one GPU (three arms, 39 RULER items): `... --gpus 1 --time 00:12:00 ... -- env V10_MINI=1 bash kvhack/tools/v10_p1.sh`

One local GPU with 24 GB: run one arm at a time, not the script's parallel pools. From the repo root, with the RULER
parquet directory in `KVH_DATA` (simonjegou/ruler @ 24adceac, folders 4096, 8192, 16384) and the store filled:
```
cd kvhack
python tools/pack_v10.py --klt $KVH_STORE/klt_v1.pt --kvzap $KVH_STORE/assets_kvzap.pt --unit head --fit all \
  --out-dir out/cand_h20c KVH_KEEP=0.2 KVH_STEP_K=1.0 KVH_STEP_V=1.5
KVH_AGNOSTIC=1 python harness.py out/cand_h20c/compress.py --skip 2 --per-task 2 \
  --revision b968826d9c46dd6066d109eabc6255188de91218 --out out/ruler_h20c.jsonl
KVH_AGNOSTIC=1 python tools/bench2.py --solution out/cand_h20c/compress.py --split dev \
  --revision b968826d9c46dd6066d109eabc6255188de91218 --out out/lb_h20c.jsonl
```
For a tunable run use `solutions/v10.py` with `KVH_ASSETS=out/cand_h20c/assets.pt KVH_KEEP=... KVH_STEP_K=...
KVH_STEP_V=... KVH_LOG=out/x.parts.jsonl` (the log gives bytes by part and the K and V error). 24 GB is untested: the
model takes 16.4 GB and a 16k item's cache 2.4 GB.

## Arms in v10_p1.sh
Packed: h20c (keep 0.20, steps 1.0/1.5), h25c (0.25, 1.0/1.5), h25d (0.25, 1.3/2.0). Tunable: h20a 0.5/0.7, h20b 0.7/1.2,
h20d 1.3/2.0, h20v 1.0/2.2 (only V pushed), h25b 0.25 at 0.7/1.2, h30d 0.30 at 1.3/2.0. RULER `--skip 2 --per-task 2` (78
items) and bench2 dev for all, MRCR dev for two.

## Pass rule and reading results
Each output row has `score`, `orig`, `nbytes`, `t_compress`, `t_decompress`. P = sum of scores / sum of the identity
scores on the same ids; ratio = sum(orig) / sum(nbytes). Compare against cand_v8g200t128 (#26) on the same items:
composite 0.6 x RULER P + 0.4 x LongBench token-F1 P not lower, ratio higher. MRCR is a stress test only. Never keep
below 0.20 (#26: keep 0.15 and 0.12 fall to 92.8 and 90.1 on RULER). Compress should stay under 15 s for a 16k item
alone. A candidate is the packed `compress.py` + `assets.pt` with both sha256 from pack_v10's output; only a person
submits.

## Not tested
- Any P number beyond 11 items; steps coarser than 0.7 / 1.2; keep 0.25 and 0.30 with the per-head basis.
- The packed per-head files on a GPU (the packed per-layer files ran; the per-head path ran unpacked).
- Speed alone on a GPU, and anything on an RTX 5090. The per-head path was regrouped (72 blocks, not 576) and is
  bit-identical to the old code (`tests/test_v10_golden.py` against `tests/v10_ref.py`); on CPU it is no faster, and
  its GPU timing has not been measured. The earlier 24 s / 18 s figures are from the old code.
- `tools/sens.py` and per-layer step multipliers (v10 has no such option yet).

## Main risks
1. The step at which P drops is unknown; if it sits near K3/V2's error the ratio at keep 0.20 is about 45x, below the
   board leader.
2. Time on the judge's GPU: the rANS loop and 576 per-block steps are the slow parts.
3. A decode error in the rANS stream raises, which fails the whole submission; it has only been exercised on about 60 items.
