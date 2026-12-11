# Kept-slot residual patch smoke at 4k

Criteria: Four frozen arms, 26 RULER 4k items + two LongBench diagnostics each on one H200, maximum 20 SU; patch must improve Pareto outcome, not merely residual MSE, before any 16k run. No official submission.

## Question and byte ceiling

Can a tiny residual patch recover task quality lost to a coarse K step better than spending the same bytes on a
finer K step? h20e showed MSE-friendly settings can lose retrieval accuracy and c14 showed precise long-copy
retrieval is sensitive to key loss, so this remains an empirical Pareto question rather than a claim that residual
repair helps.

At dv=128 a dense patched slot costs about 70 B of tensor payload (64 B values, 2 B scale, 4 B index) versus 256 B
of raw bf16 storage. **0.25% of original non-sink slots** is an intentionally small 4k prototype. Larger patch fractions,
16k inference, alternate selectors and evicted rescue are outside this run.

## Frozen arms

All use the integrated v14 code, existing head-unit basis, keep .20, V step 1.5, tail factor .5, plain rounding,
no RDQ/shrink/rownorm/layer multiplier. Patch operates only on retained coded body rows, in the y-domain, after
the real transmitted symbols have been rebuilt. Decompression reads no original cache and runs no model.

| arm | K step | patch | purpose |
|---|---:|---|---|
| k20v15 | 2.0 | off | moderately coarse no-patch control |
| k40v15 | 4.0 | off | aggressive K base and its actual bytes/P |
| k40v15p1 | 4.0 | frac .0025, median 1 | cap-only high-error protection |
| k40v15p12 | 4.0 | frac .0025, median 12 | true high-tail admission gate |

RULER all tasks, `--skip 2 --per-task 2 --lengths 4096` = 26 items/arm with a full identity reference. LongBench dev
`--limit 2` is an additional short diagnostic only. Longer inputs, MRCR validation and official/held-out items are
not used. No official score is inferred.

## Preflight and measurements

The integrated source has 212 passing tests and the key patch repairs were independently reviewed. The remaining
reviewed scope restriction is respected: this is 4k-only, patch fraction ≤ .01, each arm starts in a separate
process, and its recorded GPU memory and error log must be retained. Identity and each arm must have complete
matching item hashes; a crash or partial file is not scored as poor compression.

Record per-arm P, ratio = sum(orig)/sum(nbytes), selected patch rows/candidates/median, patch tensor bytes and total
archive bytes, scoring and total time, GPU peak statistics available from the harness, and each RULER task's results.
A meaningful patch needs row selection actually to occur.

## Decision rules

- **RD progress gate:** a patch arm is worth a larger/16k diagnostic only if RULER aggregate P is at least 3 points
  above k40v15, its ratio is at least 0.95× the corresponding no-patch base ratio, **and** the patch-arm RULER
  aggregate ratio is at least 100× on these 4k items. It also must not be worse than k20v15 in both P and ratio.
- **Drop:** if no patch arm clears all of those constraints, stop dense kept-row residual patching rather than adding
  fractions, medians or larger sets. This is a prototype stop rule, not a claim that every sparse coding direction is dead.
- **Cap-only versus median:** if median 12 admits essentially no rows while cap-only works, that is a result about
  the median guess, not permission to sweep more thresholds. If the cap itself admits nothing on RULER, the codec
  offers no evaluation signal and the experiment is inconclusive rather than a quality win.
- **Timing and failures:** any archive/decoder failure invalidates that arm. If k40v15 has valid rows but is already
  below 100× with no P recovery from patch, the aggressive base does not justify the prototype. No second driver
  attempt happens for a deterministic defect without a locally verified repair.
- **Next level only on a clear pass:** a new preregistration must justify whole-domain slices plus MRCR and 16k
  before more SU. The output here cannot establish P95, official 150× or hidden-set generalization.

The smaller LongBench readout is a sanity check, not a P pass criterion on its two items. No official submission
happens from this experiment.
