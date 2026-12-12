# r1b complete-group initial gate: cap and fail-closed rules

Criteria: One complete dev evaluation of r1b frozen `solutions/r1b574_k16v18/compress.py` against current k16v15 control and identical identity hashes, on all RULER 16k skip-2/per-task-2 items (26) plus MRCR dev (24), max 10 SU. Report aggregate only. Do not submit or evaluate hidden/test data as search.

## Why this group first

P95, long-copy and actual bytes are the candidate's current unknowns, not generic 70x arithmetic. The first ordered
checks spend budget on the long context where both the mask/data ratio and MRCR losses can disagree. RULER dev2
16k and MRCR dev are existing development parts, not called freshly held-out data. Passing them is not the last gate:
later all RULER length slices and the controller's fresh validation block are still required.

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

Evaluator outputs available to proposers: aggregate P, actual serialized ratio, group runtime and state/hashes only.
No test answers, per-example metrics or raw predictions leave this controller workspace.
