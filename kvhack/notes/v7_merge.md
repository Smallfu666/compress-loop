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

## Next gate

An independent Voldemort (DeepSeek) review of `236d042` is required before any GPU. If it passes, the smallest
experiment is a two-candidate-arm smoke (`off` versus V-only first), with an identity reference, fixed K3/V2 and
pool 1. A stress-keep paired screen follows only if artifacts, identities, timing and outputs are valid. K+V and the
uniform variant are follow-ups, not simultaneous tuning dimensions.
