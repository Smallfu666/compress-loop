# K3/K4 + row-norm smoke: the last coarse-K boundary test

Criteria: Initial real-byte gate, then 26 paired 4k RULER items on K1.6/K3/K4+row, maximum 20 SU. K4 no-row comes from #63 on identical items. No 150x or official-P claim and no official submission.

## Scope

Team results establish key row-norm gains at K1.6–2.0, not at the aggressive settings used here. This experiment
asks whether that mechanism has any useful coarse-K headroom. It is **not** assumed to reach 150x. Earlier work
estimates that even K8 may only reach roughly 90–100x; these are arithmetic estimates, not real archive bytes.

Existing baseline #63 on the same RULER settings: K2/V1.5 P 91.6 / 61.55x, K4/V1.5 P 73.8 / 74.08x.
Existing team reference: K1.6/V1.5 + K-row restoration recovers MRCR-48 96.33 at about 61x.
Common settings: keep .20, V 1.5, tail factor .5, fixed head basis, rANS, no RDQ/shrink/rownorm/layer multipliers,
no patch, no new selector.

## Stage A: real-byte preflight

Run the identity and two RULER items per diagnostic arm first: `niah_single_1,qa_1`, 4k, `--skip 2 --per-task 1`.
These are also included in the complete skip-2/per-task-2 protocol below.

| arm | norm | purpose |
|---|---|---|
| k40v15_krow | K row | K4 byte-arm; require aggregate ratio ≥70× |
| k80v15_krow | K row | K8 byte-only arm; drop it if aggregate ratio <90× |

The gate uses actual `orig/nbytes` on the two complete matching 4k items, including norm metadata. If K4+row is
below 70×, no main smoke runs and the aggressive K+norm direction stops. If K8+row is below 90×, it contributes
only the byte diagnostic and no full-P run. These thresholds are decisions for this experiment, not a reason to
rename an achieved ratio below 100x as 150x.

## Stage B: full paired RULER

Only after K4 clears Stage A, evaluate all 13 RULER tasks on 4k, `--skip 2 --per-task 2` = 26 items per arm:

- `k16v15_krow`: K1.6 + K-row reference;
- `k30v15_krow`: K3 + K-row;
- `k40v15_krow`: K4 + K-row.

Each needs complete matching identity item hashes. Report P, real aggregate ratio, max_t, task breakdown and SU.
K4 without row-norm is the matched previous #63 result; do not rerun a no-norm duplicate. Rerun baseline identity
because another model revision, protocol or item hash must never be taken from an incomparable artifact.

## Stop / advance rules

One RULER item is about 3.85P; one item of paired difference is noise, not a win.

1. If K3+row is >2 items (about 7.7 P) below K1.6+row, stop the coarse-K line. Do not advance to larger-K quality tests.
2. If K4+row recovers less than half of the previous K2→K4 gap (P < 73.8 + (91.6−73.8)/2 = **82.7**), stop K4
   and above; K3 may still be considered only if it satisfies rule 1.
3. More SU requires K3 or K4 to be within **one RULER item** of the K1.6+row aggregate P, not merely better than
   the no-norm K4 baseline.
4. Only an arm passing rule 3 goes to a separately preregistered small MRCR paired gate. Its comparison
   is the team's K1.6+row MRCR-48 = **96.33**, allowing a loss of at most 2 points and reporting n. No longer MRCR
   run gets bundled into this job without that pass.
5. Even a pass addresses only the roughly 70–85x Pareto region. Reaching 150x requires a different structural
   result and real whole-set bytes, so do not describe this smoke as a 150x candidate.

No extra fractions, normalization variants, tail changes or new shape knobs are allowed in this round. An
instrument failure must be repaired in a locally executed validation path before any retry; other experiment
failures are not free SU.
