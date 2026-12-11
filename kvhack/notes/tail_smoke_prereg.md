# Short-tail low-keep smoke

Criteria: Compare .20/tail128 and .05 at tails128/64/32/16 on complete 4k RULER, two LongBench diagnostics and a targeted 16k pair; max 20 SU. Real bytes and P must both clear preregistered gates; no official or 150x claim.

## Measurement rationale

The forced last-128 is a hard floor in v10's global budget. At .05, one **specific actual QA item at n=2193** had
all retained rows in that forced window and a useful/free-body count of zero. This is not a claim about all 4k items:
review identifies the .05/tail128 floor region as below about 2564 tokens. Reducing tail length frees both selection
and bytes, so it tests a mechanism different from the already dropped longer-tail, full-step-tail and selector-only arms.

If fewer tokens in the forced tail merely trade meaningful recent protection for high-KVzap-score rows, ratio alone
must not count as a win. If the floor was the previous selector's main problem, both freedom and quality must improve.

## Frozen arms

`v16_tail.py`, exact-default-128 compatibility intact: head-unit basis, K1.0/V1.5, tail-step multiplier .5, keep-independent
assets, rANS, no RDQ/shrink/rownorm/key-norm restoration/patch/reconstruction-query variant. Only tail count and keep
change. Small explicit tail counts are all below nbody; empty or covering-tail cases are not in this experiment.

| arm | keep | forced tail |
|---|---:|---:|
| k20_t128 | .20 | 128 |
| k05_t128 | .05 | 128 |
| k05_t64 | .05 | 64 |
| k05_t32 | .05 | 32 |
| k05_t16 | .05 | 16 |

Reference identity must be rerun on the same protocol; the narrower #61 control is not a substitute for the full 4k
RULER control here. Report each configuration's actual kept and free-body slots.

## Items and instrument checks

- RULER all 13 tasks: 4k, `--skip 2 --per-task 2` = 26 items/arm. Full matching identity hashes are required.
- LongBench dev `--limit 2`: a short auxiliary diagnostic only.
- 16k targeted pair: `niah_single_1,qa_1`, `--skip 2 --per-task 1`, because the byte gate must be evaluated on long
  rather than easy-tail-dominated inputs. These are diagnostic points, not an official/test slice.

Record kept/forced/free slots, aggregate `orig` and `nbytes`, P overall and by task with the short-QA n shown,
16k pair bytes/P, codec/total time and available peak memory. No NaN, missing matching baselines, corrupt archive,
hook leak or duplicate indices is allowed. Separate-process full-runs remain decompress-only without a model.

## Decision rules

1. **Byte gate:** the best short-tail arm needs **16k targeted aggregate ratio ≥140x** from actual `orig/nbytes`.
   Otherwise no larger low-keep experiment progresses. Values 130–140x are borderline, never renamed as 150x.
2. **P gate:** the same arm must have RULER P within **one item (about 3.85 P)** of k20/tail128. It must also have
   meaningful free-body slots, with per-task QA/needle failures reported so short-QA improvement cannot hide copied-
   span failure elsewhere. A short tail that gains bytes but violates this quality rule is not a candidate.
3. **Next gated measurement only:** both rules must hold before separately preregistering MRCR and held-out tests.
   No extra tail values, quantizer changes, norm restoration or evicted-rescue variants are allowed in this round.
4. **Stop:** if no short tail clears ratio, P and instrument validity, stop low-keep selector/evicted-rescue work
   here rather than adding rows or medians. A partial rowset invalidates the relevant metric and does not count as low P.
5. **No automatic progression:** even a pass does not establish official P95, hidden>60, official 150x or robust
   generalization; it only justifies the next explicitly budgeted paired gate.

The two LongBench items do not by themselves constitute a quality gate or an official comparison. GPU/SU includes
all rows and failures, including any deterministic driver failure, and is reported after harvesting the marker.
