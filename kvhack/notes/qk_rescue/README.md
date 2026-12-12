# Issue 92 · Recover the fine-step comparison

Job 527007 stopped before model evaluation. The scheduler marked the wrapper complete but the command returned 3. Its unconstrained estimate ranged from −218 to 1.38 million. The old fit used no test data and its positivity check correctly rejected those weights.

The recovery fits 5 WikiText segments, checks a sixth and never reads model weights in the decoder. Scale each normal equation by column norm, add a small ridge, and iteratively refit bounded coefficients on CPU. Cap their size relative to inverse mean layer energy to reduce the influence of channels near zero. This produces an approximate norm correction. A held-out p99 above 0.20 rejects it. All three non-QK arms run even if the fit fails. The packed decoder, shared tools and scoring functions stay unchanged.

Criteria: compare the .16 fine-step arm at 1.4/1.3 with .16 and .20 controls at 1.6/1.5, and test whether QK improves the fine arm at unchanged bytes. Require matched development items, valid fit, no losses against the .20 control and a higher ratio for further investigation. The .16 control has no row correction. It isolates the step change and is not the 869 submission. This small sample cannot establish official P.

Run `bash kvhack/notes/qk_rescue/run.sh` in an allocation with KVH_STORE, KVH_DATA, SB_DATA2 and the pinned model cache. The new output directory must not contain old fits or rows.
