# P23 · Allocate a fixed row count across layers

[Issue #119](https://github.com/Smallfu666/compress-loop/issues/119). CPU-only diagnostic. The ranker in all three arms sums attention from short replays of the prefix. A head retains its four sinks and last 64 rows. At a layer, adding the next row to each head increases the objective by the sum of their next-highest scores. These marginal sums decrease, so picking the largest remaining sums across layers maximizes the replay-mass objective, within the floor and cap. This argument is about retained mass, with no guarantee about future-token predictions.

The flat arm keeps the same number of rows per layer. The adaptive arm reserves half the discretionary rows at every layer and caps each at twice its original discretionary budget. The reversed control applies the same chosen lengths in reverse layer order. Unequal layers require fresh caches for each line. The P11 attention implementation computes its causal offset from each layer's actual length. The model still receives the original absolute positions. The complete P17 serialized bytes count toward the ratio.

    HF_HUB_OFFLINE=1 python -m pytest -q kvhack/notes/p23
    HF_HUB_OFFLINE=1 python -u kvhack/notes/p23/layer_budget.py

## Reproduction and outcome

5a564b8202363f01ce55c8a9e808334bec027ae4. CPU local Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca, float32, 2 threads. P11 records seeds 81/82 and P16 inventory 83/84, 112 rows, held lines 4/9/14/19/24/29. Flat P21-R vs marginal-mass lengths vs reversed lengths. 8×16 replays, global 10%, 4 sinks, 64 tail, variable layers bounded at half to twice flat free rows, K1.6 V1.5, P17 all-row centering. Synthetic only, no 8B harness, GPU, or KVH env. Hold out lines 4,9,14,19,24,29 in each document. Sum token-level losses and counts across the evaluation set, and pool bytes before taking ratios. Compare against the flat decoder with the fresh-cache check on each first held continuation.

CPU rc 0. Two tests passed including exhaustive search, 24/24 held continuations with 480 target tokens. Flat / adaptive / reversed KL 0.889191 / 0.890242 / 0.897976. The adaptive KL changes by −0.54% on records and +0.91% on inventory, +0.118% pooled. NLL 3.384532 / 3.418720 / 3.410115. Archives 49410876 / 49121532 / 49464252 bytes (40.2898× / 40.5271× / 40.2463×). Peak document duration 49.37 s CPU for all arms. The adaptive layout saved 0.586% but misses the quality gate. No GPU or contest P. The cause is undetermined. Retained mass may prioritize layers differently from downstream loss.

A regression on one format and higher pooled KL and NLL end this line of work. These small-model ratios cannot be compared with an 8B leaderboard ratio.
