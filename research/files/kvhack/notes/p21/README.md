# P21 · Batch-greedy coverage of replay queries

Issue #117. The full-prefix replay cache is shared across arms. Each grouped replay query has nonnegative masses on the prefix and a causal denominator that includes the current local fragment. R ranks rows by total replay mass. C maximizes a concave utility approximately. Starting with the four sinks and 64 tail positions, rank each unselected position by the sum of its query masses divided by 0.05 plus the corresponding query's already-covered mass. Keep the highest scores for one quarter of the free budget, then update all denominators. Repeat for four batches. No extra weights or metadata are sent. Only public model weights and synthetic documents are used.

## Reproduce

From the repository root with the cached Qwen3-0.6B model, revision c1899de289a04d12100db370d81485cdf75e47ca.

    HF_HUB_OFFLINE=1 python -m pytest -q kvhack/notes/p21
    HF_HUB_OFFLINE=1 python -u kvhack/notes/p21/coverage_probe.py

Seeds 61–62 use P11 records, 63–64 P16 inventory. Hold out lookup lines 4, 9, 14, 19, 24 and 29. Compare whole-model predictions after reloading both P17 all-position centered archives, with 10% of rows per head. Score each token once. The run uses P17's diagnostic codec, which differs from the 8B submission.

## Result at 8ad7de3

Complete, CPU rc 0, 2/2 unit checks and 24/24 held synthetic continuations (482 target tokens). Across 387744 retained rows 17926 were replaced. KL 0.854938 → 0.851758 (−0.372%), records 0.889244 → 0.877638 but inventory 0.816720 → 0.822928. NLL 3.360946 → 3.349815, agreement 61.203% → 61.411%. Actual serialized totals 49139964 → 49217468 bytes, diagnostic 40.412× → 40.348×. Worst document 47.44 s CPU (six continuations, both arms). No 8B or board P. The coverage selector misses both the 5% KL target and the improvement-on-each-format condition. Cause unproven. One possible reason is that mass under sampled replay queries poorly predicts which features matter to future answers.

The previous run establishes a comparison with pooled attention on a fixed head budget. It does not test transferring budget between heads.

[H2O](https://arxiv.org/abs/2306.14048) motivates greedy selection using changing attention statistics. Its analysis does not establish a guarantee for these four batches. [Ada-KV](https://arxiv.org/abs/2407.11550) separately changes the head budget under a total constraint. A test of that idea must count uneven retained lengths and any padding in the actual archive.
