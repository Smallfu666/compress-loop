# Issue 92 · Recover the fine-step comparison

Job 527007 stopped before model evaluation. The scheduler marked the wrapper complete but the command returned 3. Its unconstrained estimate ranged from −218 to 1.38 million. The old fit used no test data and its positivity check correctly rejected those weights.

The recovery fits 5 WikiText segments, checks a sixth and never reads model weights in the decoder. Scale each normal equation by column norm, add a small ridge, and iteratively refit bounded coefficients on CPU. Cap their size relative to inverse mean channel energy to reduce the influence of channels near zero. This produces an approximate norm correction. A held-out p99 above 0.20 rejects it. All three non-QK arms run even if the fit fails. The packed decoder, shared tools and scoring functions stay unchanged.

Criteria: compare the .16 fine-step arm at 1.4/1.3 with .16 and .20 controls at 1.6/1.5, and test whether QK improves the fine arm at unchanged bytes. Require matched development items, valid fit, no losses against the .20 control and a higher ratio for further investigation. The .16 control has no row correction. It isolates the step change and is not the 869 submission. This small sample cannot establish official P.

Run `bash kvhack/notes/qk_rescue/run.sh` in an allocation with KVH_STORE, KVH_DATA, SB_DATA2 and the pinned model cache. The new output directory must not contain old fits or rows.


The first repair (161130c) bounded all channels by inverse mean layer energy. This gave a held-out p99 of 0.37483, failing the 0.20 check. For a retry the bound applies to each channel's average contribution instead. Keep the same acceptance test and use `run.sh --only-qk` to evaluate only the missing arm on the same items. Pair it with the previous control records by protocol, revision, hashes and IDs, and verify the bytes match the fine arm.

## Public dev results

On H100, job 527043 finished all 19 identity and plain comparisons and returned 1 for the rejected first fit. Job 527044 (fd11518) ran the 19 missing QK items and returned 0. All coefficients were positive and the sixth segment gave median 0.01045, p99 0.09115 and maximum 0.63683. The resulting qk.pt SHA256 is `423d07a5f075c0d408a37aff4c0516365c52ebfb6ea537097005711ef4259839`.

| Keep and K/V steps | Total score / identity | Ratio | Containment P | Max time |
|---|---:|---:|---:|---:|
| .20, 1.6/1.5 | 13/13 | 59.987× | 100 | 19.55 s |
| .16, 1.6/1.5 | 12.9/13 | 73.089× | 99.231 | 20.34 s |
| .16, 1.4/1.3 | 12.9/13 | 65.784× | 99.231 | 21.52 s |
| .16, 1.4/1.3 with QK | 12.9/13 | 65.784× | 99.231 | 24.62 s |

Each .16 arm lost 0.1 on cwe relative to .20. The 13 RULER 4k items gave 10.9/12 (P90.833). Three LongBench items gave 2/1 and all three MRCR identity answers missed, making MRCR P undefined. The pooled P therefore overstates the evidence for passing 95. QK changed seven predictions at identical archive sizes, with zero containment score changes and MRCR relative difflib down from 98.496 to 95.358. Finer steps cost bytes without recovering the loss. The other c37 settings remain untested here.

Recompute with `python kvhack/notes/qk_rescue/compare.py FIRST_JSONL RETRY_JSONL` using the paired records in job order. Raw prompts, logs and calibration tensors stay outside Git.
