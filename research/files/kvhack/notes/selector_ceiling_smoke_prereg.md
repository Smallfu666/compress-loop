# Selector ceiling smoke: keep .05 and the actual bytes at ~150x

Criteria: Complete 6 RULER + 2 LongBench diagnostic rows on one H200 within 20 SU; 16k real-byte gate first, then paired selector loss; partial/mismatched rows are never a pass; no official submission.

Preregistered for the first selector-ceiling GPU run on `research/kimi-r150` at `7fc602a`. The integrated v15 code
passed 177 tests on the same tree, a fresh review and a lead code walk; it has not run the real 8B model or any GPU.
This is a diagnostic, not a candidate evaluation and not an official score estimate.

## Question

At keep .05 with h20c coding, is there actual byte headroom for about 150x, and does the selection gap tell us to
invest in a question-agnostic selector or stop? Oracle/recon do extra model computation in compress and cannot be
treated as submission codecs. Decompression is tensor-only in all modes.

## Frozen arms

Common v10 codec: head-unit fixed basis and keep-independent assets, K step 1.0, V step 1.5, tail factor .5,
sinks 4, tail 128, rANS, no RDQ/shrink/rownorm/sensitivity/context coder/kept-residual patch. Only `KVH_SELECT` and
`KVH_KEEP` vary. `KVH_LOOK=64` for the oracle.

| arm | keep | score source | role |
|---|---:|---|---|
| k20 | .20 | KVzap | reference |
| k05 | .05 | same KVzap | low-keep control |
| r05 | .05 | reconstruction cross-query | question-agnostic diagnostic |
| o05 | .05 | greedy lookahead | diagnostic upper bound, never a candidate |

Items, using the same identity baselines and immutable dev data:
- RULER `niah_single_1,qa_1`, `--skip 2 --per-task 1 --lengths 4096,8192,16384` = 6 items/arm;
- LongBench `tools/bench2.py --split dev --limit 2` = 2 additional diagnostic items/arm.

Metrics remain separate by dataset/protocol. No RULER slots 100+, MRCR validation, leaderboard items or hidden
data are used. No tuning resets or extra arms are allowed. There is no composite target fitted to these outputs.

## Instrument and SU gates

One H200, one allocation, **20 SU maximum** (20-minute wall allocation), including a generic-text KLT rebuild only
if the configured store is missing. No second GPU job retries the same deterministic defect.

The job records commit/config/assets hashes, model/data revision, per-arm kept-slot count, selector extra
seconds/intermediate estimate, real `orig`, `nbytes`, P, total time and available memory/GPU information. Required:
zero residual hooks, finite tensors, matching hashes, explicit row counts, and fresh decoder consistency. A crash is
not a low-quality candidate. Partial rows cannot pass the P criteria.

## Decision rules

1. **Real-byte gate first:** if all three .05 arms store the first 16k RULER item below 130x, stop selection-only
   here. 16k should amortize fixed assets best; shortfall supplies no support for near-150x. This single item is
   never sufficient to claim success, and 130–140 remains grey, not a pass.
2. **Negative oracle ceiling:** after complete matching rows, if o05 is more than 10 P below k20 on the same items,
   reject the .05 selector-only direction for this smoke. Use per-item failures to distinguish a large reproducible
   loss from small-sample flukes; do not strengthen the claim to every workload.
3. **Positive selector gap:** consider a larger selector study only if one .05 arm has RULER aggregate ≥140x,
   o05 is within about 3 P of k20, and k05 loses at least 3 more P than o05. This says only that a better selector
   could matter. A good oracle alone cannot prove a question-agnostic selector exists; r05 is separately judged as
   a leading proxy.
4. **Grey zone:** at ratio 130–140 or oracle 3–10 points below the reference, do not add tiny-set runs or candidates
   until a different axis or a properly sized fresh experiment is justified. Do not implement evicted rescue merely
   because the oracle looks good.
5. **Timing:** log selector computation and codec time separately. Only k20/k05 are deployable modes. r05/o05 can
   diagnose a ceiling despite their diagnostic costs but cannot meet a judge gate by assertion. A candidate moving
   past smoke needs isolated 16k timing and the every-slice + MRCR gate from #56/#57.
6. **Invalidations:** hook leaks, item-hash mismatches, NaN/Inf, incomplete baselines or deterministic two-mode
   failures invalidate the measurement. No free automatic resubmission is permitted.

## What this cannot decide

This smoke does not establish P95, hidden>60, official 150x, generalizable selector improvement or even the value
of reconstruction credit. A weak outcome ends investment rather than forcing 150x. A useful outcome first leads to
an explicit larger paired experiment with a declared noise floor and full remaining budget, not a leaderboard claim.
