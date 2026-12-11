# v7_merge: soft eviction without changing the keep set

Status: implementation and CPU contracts only. No quality claim and no GPU has been run.

## Hypothesis and change

At a fixed v5 keep set and tier configuration, hard eviction may discard useful context that reconstruction scores
rank below the cutoff. `solutions/v7_merge.py` instead assigns every token to its nearest retained position in the
same layer and head, then replaces the retained row with a weighted local reduction:

- `KVH_MERGE=off`: unmodified v5 behavior;
- `KVH_MERGE=v`: merge values only, leaving keys untouched;
- `KVH_MERGE=kv`: merge both keys and values;
- `KVH_MERGE_WEIGHT=score`: use finite pre-sink/tail reconstruction credit with a small relative floor;
- `KVH_MERGE_WEIGHT=uniform`: give every member equal weight.

The reduction happens after the same centring and optional Hadamard rotation as v5, before row quantisation. These
linear transforms preserve the meaning of a weighted average, but quantisation error and entropy-coded byte length
can change. Counts, masks, selected positions, tier bits and artifact fields do not change. No positions or other
metadata are added, decompression is unchanged and uses no model.

Implementation commit: `236d042`. This solution is deliberately based on v5, not v6, so the experiment does not mix
merging with KVzip+, global scope, anchor, local denominator, LZMA or RMS8.

## CPU evidence (2026-12-11, dev items: none)

Command:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 uv run --frozen python -m unittest discover -s kvhack/tests -v
```

Result: 36 tests passed in 5.211 s. The six new tests cover exact off/v5 byte identity, nearest-anchor assignment
including a left tie, independent loop checks for score and uniform reductions, all-zero score groups, V-only key
invariance, finite artifacts and roundtrips in all three modes, unchanged masks, and invalid switches.

No P, ratio, task result, latency, peak memory or SU is reported: there has been no model-quality run on real dev
items. The little Qwen model in the CPU contract suite is not quality evidence.

## Risks the test suite does not answer

- A local average is not attention-preserving: averaging post-RoPE keys can blur needle identity, while averaging
  values can dilute a high-importance retained token with many low-value neighbours.
- Score weighting may either reduce or amplify this dilution. `pool=31` spreads credit over spans and can change
  group weights substantially.
- V-only is safer for key retrieval but cannot preserve attention mass on evicted keys; K+V may help chains but is
  more likely to damage multikey retrieval. They are separate arms, not one conclusion.
- Compressed nbytes may move even though the schema and slot counts are fixed. Ratio must be measured, not assumed.

## Independent implementation review

A separate Voldemort (DeepSeek) job reviewed `236d042` and returned GO only for pool 1 and off versus V-only. It
independently checked nearest-anchor indexing against brute force on 2,105 small cases with no mismatch, and found
no decompress/model-interface blocker. It could not rerun the Torch suite in its minimal review environment; the
local 36-test result above remains a separate check.

Findings adopted for the first smoke: pool 31 is excluded because max-pooled credit changes merge weights; K+V is
excluded because averaging post-RoPE keys can shrink their norms and confuse retrieval. The review also identified
anchor dilution as a quality risk, not a correctness bug. A future pool>1 version must retain pre-pool merge credit
and add explicit tests. Raising on non-finite reconstruction scores is kept fail-closed for this smoke. Actual
entropy-coded nbytes must be measured; identical schema and counts do not guarantee identical bytes.

## Smoke preregistration

Question: can the exact `236d042` solution run through the agnostic production harness in off and V-only modes,
produce a valid identity-referenced pair, and leave enough per-item evidence to decide whether a stress screen is
worth doing? The smoke is not powered to answer the quality hypothesis.

Prediction: both candidate arms complete and V-only changes at least one quantized value or saved byte count; no
direction of task-score change is predicted at n=2.

Claim ceiling: implementation and observability on two named dev items at 4096 length. No claim about P, ratio
improvement, adoption, 16k quality, RTX 5090 latency, other keeps, pool 31, K+V or the hidden set.

Criteria:
- PASS: identity, off and V-only each produce both selected dev rows; all three use the same model revision and
  agnostic protocol; identity hashes match across arms; JSON contains nbytes, score, four `t_*` fields and peak_gb;
  every finite-artifact/harness assertion succeeds; results land under `out/`.
- FAIL-STRUCTURAL: any candidate row fails the harness, a hook remains, an output is non-finite, or the two modes
  have different masks/counts. Do not start a quality screen before reconciling it.
- VOID-INSTRUMENT: missing files, fewer than two rows in an arm, an arm never reached, baseline/protocol/identity
  mismatch, or a missing timing field. Never substitute a partial result for a complete two-row pair.
- INCONCLUSIVE-NOOP: off and V-only have identical saved bytes and predictions on both rows. Inspect artifacts or
  add an execution marker before spending on a quality screen; do not interpret this as evidence for or against P.
- TIME-NOT-VALIDATED: record H200 times and peak_gb but make no RTX 5090 claim. Two single-run arms cannot resolve
  run-to-run timing noise and no ABBA timing claim is intended.

Arms, in order: identity reference; `KVH_MERGE=off`; `KVH_MERGE=v KVH_MERGE_WEIGHT=score`. Every candidate uses
`KVH_TIERS=0.125:3/2`, layer scope, pool 1, chunk 2048, qsub 1024, KVH_FWD=0, mean aggregation, max lookmix, sink 4,
tail 16, rotation/centring/Lloyd/zlib enabled and RMS8 disabled. Items are dev `--skip 0`, seed `kvh`, length 4096,
per-task 1 on `niah_multikey_3,cwe`, exactly once for this smoke. The identity reference supplies baseline scores.

Wall budget: one GPU job with a 20-minute limit, therefore at most 20 SU. Each of the three arms gets a 6-minute
timeout; a later arm starts only when the inner command has at least 6 minutes remaining. Outputs are written per
arm before that gate can fire. Only the two candidate configurations count as comparison arms; identity is reference.

## Smoke execution 1: VOID-INSTRUMENT

Job `1008065` at submitted tree `e4564c5` ended after 7 s with marker `exit_status=2`, `rc_main=2` (about 0.12
H200 SU by the allocated-seconds formula). The only result file is the successful CUDA/preflight log; identity, off
and V-only never produced item rows. Before the harness started, the identity command invoked Python with `bash` as
its script argument and exited because no such file existed. The cause was the shell form
`env KVH_PYTHON= python bash ...`: an empty assignment followed by the external command `python`. A local minimal
reproduction returned the same rc 2 and missing-`bash` error; changing only the assignment to `KVH_PYTHON=python`
invoked Bash with the intended arguments. No venv-fallback failure occurred, and no quality or timing conclusion is
allowed from this job. This is the registered VOID-INSTRUMENT case, not a method failure. One instrument-only retry
is allowed with solution `236d042`, the preregistered configuration and only the corrected identity command; the
submitted tree may add this result note without changing solution or experiment settings.

## Smoke execution 2: VOID-INSTRUMENT and stop

Job `1008110`, submitted from the notes-only tree `eb754d1`, ended after 25 allocated seconds with marker
`exit_status=1`, `rc_main=1` (about 0.42 SU; 0.54 SU total with job `1008065`). The corrected command reached the
harness, but item loading failed before model loading: `KVH_DATA` was unset and the default repository data path
does not contain the dev parquet. No candidate arm started and no item result exists.

Comparison with the working calibration instructions found the omitted setup: resolve the pinned public dataset
revision with `snapshot_download`, set `KVH_DATA` to that returned directory, and assert the requested length files
exist before any arm. This explains the failure independently of the solution. Nevertheless this is the second
consecutive instrument failure. Per the registered stop discipline, **no third B1 smoke will be sent by this lead**.
The correction is recorded for a later explicitly restarted experiment or for another lead; it is not authorization
to keep retrying. Both failed jobs are VOID-INSTRUMENT and say nothing about soft-merge quality, bytes or latency.

Restart authorization: lead A subsequently ruled on 2026-12-11 that the two causes are understood and explicitly
reopened this smoke, supplying the exact working environment block used by the successful jobs. This is a separate,
named restart, not a silent relaxation of the stop rule. The sole retry remains the same two-item off/V-only smoke,
now with the supplied data-resolution preflight; no full 78-item run is allowed. The earlier stop text remains above
as the historical decision before that authorization.

## Smoke execution 3: structural PASS, quality unresolved

Job `1008196` using supplied data setup completed with marker `exit_status=0`, elapsed 93 s (about 1.55 SU; 2.09
SU over all three B1 jobs). All identity, off and V-only runs produced the same two dev items with matching identities
and protocols. Their ratio was about 50.3, masks/counts agreed, tensors were finite, artifacts and outputs landed as
registered, and no hooks remained. Peak allocation was 17.84 GiB, worst end-to-end H200 item time 5.40 s.

The two items do **not** establish a quality improvement: off scored 0/0.7 on niah_multikey_3/cwe, V-only scored
1/0.5, so V-only recovered the needle but lost graded cwe credit. Total artifact bytes rose 0.063% (off 27,023,102,
V-only 27,040,126), so matching layout does not imply identical compressed bytes. This is a mixed, unpowered smoke
signal, not an adopt/drop result and not a generalization to 16k or the official scorer. No ABBA timing comparison
was done.

## Next gate

The structural smoke passed. However the official/dataset mismatch remains unsettled, and further B1/B2 experiments
are behind the public-evidence-motivated channel-mixed-bits card. Before any future candidate uses variable length,
base on the current pad-to-n solution interface from lead A rather than the short-cache version measured here. Future
local comparisons stay pool 1 at stress keep 0.125 only after dataset/scorer calibration and independent review. K+V,
pool>1, uniform weights and anchor-preserving reductions remain follow-ups, not automatic next steps.
