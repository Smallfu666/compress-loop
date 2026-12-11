The [survey and code review](codex_survey.md) includes 28 verified primary references and seven ranked experiments.

The first test is a matched-byte v2 comparison. Keeping **19% of slots at 4 bits, 25% at 3 bits, or 37% at 2 bits** produced **20.27×, 20.33×, and 20.20×** respectively in CPU serialization checks. Comparing those settings on identical RULER items isolates whether broader coverage or finer precision preserves more answers.

The audit also found that `query_window=0` makes every eviction score infinite. At 16k, the scoring logits alone would require 32 GiB.

Only synthetic CPU checks were run. Qwen3-8B performance at the 95 threshold and RTX 5090 latency remain unverified.