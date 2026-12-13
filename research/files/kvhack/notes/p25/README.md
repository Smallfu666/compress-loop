# P25 · Independent dictionary addresses

An ablation of P24. Split the key into alternating channels with both members of each RoPE pair in the same group. Give each group and the value vector separate addresses. At length n after the exact four sinks, each key table gets floor(n/64) entries and V gets floor(n/128), with at least one slot. The decoder interleaves the decoded key channels and rotates each key at its original position. All metadata and centers are charged. No fixed assets are used.

From the repository root, with a fresh output directory and the same cached Qwen3-0.6B as P24, use

    mkdir -p .runs
    python kvhack/notes/p25/build.py
    HF_HUB_OFFLINE=1 python kvhack/notes/p25/check.py

The check runs the P24 interface tests on the standalone source including the fresh-process read. It constructs full 36-layer shape archives, then runs the same two synthetic prefixes and 12 held continuations as the P24 component diagnostic. The counterfactuals with exact original tensors are not available to the deployable decoder.

Complete, CPU rc 0. 14 tests pass. The 36-layer shape archives yield 130.508× / 128.090× / 121.209× at 4k/8k/16k. On the two actual Qwen3-0.6B inputs (12 held continuations, 243 targets), P24→P25 pooled compression 145.299×→131.124×, KL 1.63838→1.73451, NLL 4.27814→4.33043 and agreement 36.21%→31.69%. KL worsens on both inputs. With exact V the diagnostic KL is 1.62740 vs 1.62957. With exact K it is 0.85341 vs 0.61597. Slowest complete CPU document 40.19 s. No 8B GPU run or competition score. Reject. The smaller V table may account for some degradation. The split does not demonstrate better key reconstruction.
