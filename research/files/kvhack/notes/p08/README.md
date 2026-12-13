# P08: independent re-check of #94 reuse 1.35 on new public items

**What is tested.** The candidate from #94 at dba3c97, unchanged:
- KVzap keep .20, K step 1.6, V step 1.5, tail 128 at half step;
- three-pass context coder with side coding, pack2;
- `KVH_REUSE=1.35`.

**Expected artifact.** `compress.py` sha256 a10c56facd33…, `assets.pt` 190b6691ecfc…. The job re-packs from this tree
and stops (exit 3) if either hash differs.

**Control.** The same pack with `KVH_REUSE=0`, run in the same job. For MRCR dev and RULER 8k, the cached c30_side
records (same decode as #758) are also compared. One item of each family is run in both, to check that the cache
matches.

## Items (fixed before the run, by index, never by score)

None of these items was used in #94, which used RULER 16k offset 2, MRCR dev [::4] and LongBench dev [::6].

| family | source | indices | lengths (tokens) |
|---|---|---|---|
| MRCR dev | mrcr-dev | [2::4] | 4.2k–16.0k |
| MRCR validation | mrcr-validation | [0::4] | 4.4k–15.2k |
| RULER 8k dev2 | `--skip 2 --per-task 2`, 8192 | [3::4] | 6.5k–11.1k |
| LongBench dev | bench2-dev | [3::6] | 6.3k–15.2k |

That is 24 items, 12 of them MRCR.

## Pre-registered reading

1. **Integrity:**
   - both packs reproduce or are hash-checked;
   - every row carries the item hash, revision b968826d and protocol agnostic:mask=normal;
   - inner return codes are 0;
   - cached controls are used only where id, item hash, revision, protocol and `orig` all match.
2. **Quality:**
   - per item, raw case-insensitive containment, compared with the control on the same item;
   - report gains, losses, and the sums against identity.
   - Confirmed only if there are 0 net losses against the control.
3. **Rate:**
   - real serialized bytes summed over matched items, per family and pooled;
   - #94's bar is ≥ 5% pooled saving.
   - Expected from #94: most of the saving on RULER, about 1–2% on MRCR and LongBench.
4. **Time:**
   - the largest single-item `t_total` on the shared H200, with two processes on one GPU;
   - this is not a 5090 measurement.

A pass supports only a submission decision by the person. It is not an official score.

## Reproduce

Inside a one-GPU allocation, from `kvhack/`, with the team's offline caches: see `job.sh` in the issue.
Then pair the records with `notes/p08/pair.py`.

## Result (job 527160, H200, 6:21, inner rc tight=0 control=0)

Re-packed `compress.py` a10c56facd33 and `assets.pt` 190b6691ecfc, both matching the candidate. The control packed to
compress.py ff5c012e66c3 with the same assets.

The two cache checks matched exactly: the same prediction and the same bytes as c30_side, on one MRCR item and one
RULER item.

| family | n | containment identity / control / tight | +/− vs control | ratio control → tight | bytes saved | max item time |
|---|---|---|---|---|---|---|
| MRCR dev | 6 | 1 / 1 / 1 | 0 / 0 | 70.81 → 72.49 | 2.32% | 33.9 s |
| MRCR validation | 6 | 1 / 0 / 0 | 0 / 0 | 70.81 → 72.26 | 2.00% | 35.6 s |
| RULER 8k | 6 | 4.9 / 6 / 6 | 0 / 0 | 71.24 → 73.45 | 3.01% | 7.5 s |
| LongBench dev | 6 | 0 / 1 / 1 | 0 / 0 | 74.47 → 75.02 | 0.73% | 9.4 s |
| pooled | 24 | 6.9 / 8 / 8 | 0 / 0 | 71.85 → 73.31 | 1.98% | 35.6 s |

- Pooled bytes: 457,707,352 (control) → 448,640,664 (tight).
- 12 of the 14 same-job pairs give identical text.
- Peak memory is 21.5 GB.
- Times are from two processes sharing one H200.

**Reading:**
- **Quality** is confirmed: 0 net losses against the control, on 24 new items.
- **Rate** misses #94's 5% bar on these items: 1.98% pooled. On RULER 8k the saving is 3.0%, against #94's 13.5% on
  RULER 16k offset 2.
- Most of #94's saving came from those RULER 16k items, so the gain depends on the content and is smaller on this
  mix.
- The MRCR identity containment here is 1/6 and 1/6, so containment barely discriminates on these items.
