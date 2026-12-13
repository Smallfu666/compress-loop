# threeband_v1 — one length rule, three rate points, measured per band

Every band was measured on its own 13 RULER items (skip 8, per-task 1, identity paired) in jobs 1031978 (4k),
1032140 (8k) and 1031999 (16k). No parameter is extrapolated.

| band | what it does | measured score | measured ratio |
|---|---|---|---|
| n <= 6144 | uniform, step **3.1036**, every position | 12.00/13 (identity 13.00) | 148.04x |
| 6144 < n <= 12000 | tier q.25, tail rank **512/256** at step **3.0** | **10.22/13** (ref20 10.32 = 99%) | 224.70x |
| n > 12000 | tier q.25, tail rank 128/64 at step 6.0 | 10.00/13 (ref20 10.90 = 92%) | 382.98x |

The middle band is the finding of job 1032140: the 8k collapse was a rank/step mismatch, not a hard length. Six arms
at 8k, q .25/.35/.50 x lo 256/128 and 512/256 x f_lo 3.0/4.5, gave 6.92 to 10.22 of 13; the winner is a *wider* tail at
a *finer* step (512/256, 3.0), the opposite of the 16k optimum.

| | |
|---|---|
| `compress.py` | sha256 `9d950cfed9aad1bb036ef151c5cc304375a8df0c8b37de96b2eda223511036a8` |
| `assets.pt` | sha256 `f1ced1ca0886e54a909253f11d1de82d54aafe2518c5919845caa88ffa485d86`, 90,565,941 B, kind `p1h` |
| container | S3's slim container (`slim=True`) |
| header | `MODE="tier"`, `Q=0.25`, `RK/RV=1280/1024`, `UNIFORM_BELOW=6144`, `F_SHORT=3.1036`, `MID_BELOW=12000`, `RK_LO_MID/RV_LO_MID=512/256`, `F_LO_MID=3.0`, `RK_LO/RV_LO=128/64`, `F_LO=6.0` |

## Expected with the slim container

4k about 151x, 8k about 229x, 16k about 391x. Byte-weighted over equal item counts at 4k:8k:16k (bytes go as n):
`147456 / ((4*975 + 8*640 + 16*377)/28) = 147456/538 = 274x`.

## Verified

CPU, no model: `KVCompressor(None,None)` -> `observe_prefill(0, randn(1,n,4096), None, None, None)` -> `compress` ->
`torch.save/load` -> `decompress`, at n = 4000 / 8000 / 16000. Each band reports its own ranks and steps (3.1036
uniform; 512/256 at 3.0; 128/64 at 6.0), rows = n, values finite, sink bit-exact.

## Honest limits

Quality is 92-99% of ref20 per band, i.e. with official ~ 0.8611 x P_rel an official P near 80-88: this is a **ratio**
candidate, not a pass candidate. 274x is short of 300x; reaching 300x needs the 16k band at ~340 B/token, which costs
the three needle items it already loses.
