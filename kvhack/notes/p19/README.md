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
