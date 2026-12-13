# r1b complete-group initial gate: cap and fail-closed rules

Criteria: One complete dev evaluation of r1b frozen `solutions/r1b574_k16v18/compress.py` against current k16v15 control and identical identity hashes, on complete RULER dev skip-2/per-task-2 across 4k/8k/16k (78) plus MRCR dev+validation (48), max 10 SU. Report aggregate only. Do not submit or evaluate hidden/test data as search.

## Why this group first

Do not judge P95 by a 16k+biased subset. RULER needs all 13 tasks × 2 items × {4k,8k,16k} = 78 items with paired
identity, while MRCR dev+validation supplies 48 long-copy items. RULER dev2 and MRCR dev/validation blocks
have already appeared in prior research, so this is not fresh held-out evidence; the controller-only unused block
is for a later frozen finalist, not for tuning. Report each RULER length separately and don't hide loss in aggregate QA.

## Frozen candidate and control

- Candidate: `solutions/r1b574_k16v18`, candidate commit `98fb6eff359738e1841d5eb1458d687da8c33768`.
- compress sha256 `8dfe404d57c62bb8a19fb159f9004f98c8be28343e84f6e9fb8ca5fb6c8f294e`; assets sha256
  `3164217bd61745a264b4fbf2ec7f3154cc777c75942e2a3eb6fe7751845dca24`.
- Control: current k16v15 (K1.6/V1.5), built with same head-unitalised assets, not an untested assertion of official
  663 artifacts. Official 663 remains the performance/ratio reference to evaluate against with matching protocol.
- MRCR dev is the more widely tested/diagnostic but still sensitive gate, not per-example outputs returned to any proposer.

## Algebra and status

RULER/MRCR complete rows and identity item_hash are mandatory. `P = 100 * sum candidate score / sum matched identity score`;
`ratio = sum original / sum actual_nbytes`. Record max_total/compress/decompress seconds, coverage, byte/checksum
count and exact source/commits/versions. Partial rows, OOM, timeout or broken markers remain diagnostics and cannot
declare a candidate or falsify it for quality.

## Outcome boundaries

- If the measured budget/time needed exceeds 10 SU, stop with a partial diagnostic and re-cost appropriately, without
  silently raising it. Aggregate state still records elapsed/allocated SU.
- If P < 95 or the actual ratio doesn't beat 663 (or the high-R 574 baseline chosen for refinement), reject current candidate.
- If key directions are physically restored but long-copy loses the previous baseline, do not call it a Pareto upgrade —
  even if coefficient MSE falls. A real own-byte positive case isn't meaningful when the long-retrieval route disintegrates.

## Evaluation scope and risks

The paired k16v15 control must use the same head-only assets lineage from this controller workspace. Official 663 is
external reference only, not the paired comparison. Do not compare generic proxy ratios directly with parents' official ratios.

V1.8 lacks earlier MRCR validation. Long-copy is therefore a required failure test, not an optional extra. Device/GPU type
and partial group coverage must be included for timing claims. H200 results do not prove RTX5090 timing or hidden P.

Evaluator outputs available to proposers: aggregate P, actual serialized ratio, group runtime and state/hashes only.
No test answers, per-example metrics or raw predictions leave this controller workspace.
