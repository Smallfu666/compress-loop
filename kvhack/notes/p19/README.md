# P19: c36's V shrinkage (`KVH_VSHRINK=7`) on #758's decode, MRCR first

**What is tested.** The #758 decode without reuse:
- KVzap keep .20, K step 1.6, V step 1.5, tail 128 at half step;
- three-pass context coder with side coding, pack2, `KVH_REUSE=0`.

The control packs to `compress.py` ff5c012e66c3 with `assets.pt` 190b6691ecfc, as in #101. The only change is
`KVH_VSHRINK=7`.

**Why.** #93 (c36) found +4.0% ratio at no measured loss, but on another coder and with **no MRCR item at all**.
Its shards were LongBench dev+val and RULER r16, s16, t16 and r8.

## Items (fixed before the run, by index)

| family | indices | control rows |
|---|---|---|
| MRCR dev | [2::4], 6 items | c30_side (equal to the #101 control) |
| MRCR validation | [0::4], 6 items | the #101 job control (ff5c012e66c3) |
| RULER 4k dev2 | [3::4], 6 items | c30_side |
| LongBench dev | [3::6], 6 items | the #101 job control |

MRCR and RULER 4k were not in c36. The LongBench items overlap c36's LongBench dev, so they are not independent of
c36's choice of λ.

The job also re-runs the control on one MRCR item and one RULER item, to check that the cached rows still match.

## Pre-registered reading

- **Integrity:** the control pack must hash to ff5c012e66c3, or the job stops. Inner return codes must be 0. Cached
  rows must match on id, item hash, n, orig and protocol.
- **Quality:** raw case-insensitive containment per item against the control.
  - **Confirmed only with 0 net losses.**
  - Changed predictions are counted.
- **Rate:** real bytes, per family and pooled. c36's +4.0% is the expectation, not a bar.
- **Not an official score;** no submission from this session.

## Result (job on one H200, b7921e2, 4 min 24 s, outer and inner rc 0)

**Integrity**
- The control re-packed to `compress.py` ff5c012e66c3 with `assets.pt` 190b6691ecfc, as in #101.
- The V shrinkage pack is `compress.py` 98dd6d4cd62d with the same assets. `assets.pt` is 100,763,271 B
  (96.1 MiB of the 100 MiB cap).
- The cache-check rows equal the cached control exactly (prediction, bytes and item hash): MRCR 2needle-4096-a2080d34b9
  and RULER 4096-niah_single_2-3.
- Protocol `agnostic:mask=normal`, revision b968826d9c46.

**Per family** (`out/pair.txt`; raw containment; the ratio is local):

| family | n | +/- | ratio control → V shrink 7 | bytes saved |
|---|---|---|---|---|
| MRCR dev | 6 | +0/-0 | 70.81 → 73.60 | 3.79% |
| MRCR validation | 6 | +0/-0 | 70.81 → 73.60 | 3.80% |
| RULER 4k | 6 | +0/-0 | 65.40 → 67.45 | 3.05% |
| LongBench dev | 6 | +0/-0 | 74.47 → 77.63 | 4.06% |
| pooled | 24 | **+0/-0** | 71.16 → 73.95 | **3.77%** |

- Pooled bytes: 407,299,992 → 391,927,768.
- Slowest item 22.8 s; compress ≤ 1.63 s, decompress ≤ 2.87 s; peak 21.6 GB.

**By the pre-registered rule this is confirmed (0 net losses).**

**What weakens it**
- **11 of 24 predictions changed:** 7 of the 12 MRCR items, 1 RULER and 3 LongBench.
- **MRCR's own score** (the row's `mrcr` field):
  - dev 2.281 → 2.123, from −0.116 and −0.042 on two 2-needle items;
  - validation 2.273 → 2.278.
- LongBench token F1 2.393 → 2.485.
- **#94 also had 0/0 on 24 items** and then missed the official gate (P 92.10). The lossless repack #985 got
  P 90.43. A 24-item paired check cannot certify P ≥ 95 at this margin.
