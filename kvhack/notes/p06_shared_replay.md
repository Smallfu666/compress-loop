# Checking P06 with one shared prefix

This CPU check for #99 uses the tiny Qwen3 fixtures in `p06_kl_eval.py`. It evaluates all 40 segments after one copy of each layer's context cache. Its purpose is to check the replay calculation before scaling it up.

Use the original context length for the first new position in every segment. Flatten the 40 sequences into one batch element. A query can attend to the past positions allowed by its KV head and to the causal part of its own segment. Keep the groups of query heads contiguous as in the harness. Restore the test attention implementation after each forward.

Run the following from the root in an isolated CPU interpreter with the existing contest environment.

    OMP_NUM_THREADS=1 python -m pytest -qs kvhack/notes/test_p06*.py

All 10 tests passed on CPU, including the six original tests. The four additional tests cover the direction of KL, uncompressed replay against a direct forward, causal boundaries, unequal per-head masks, masked-row corruption, segment permutation, cross-segment isolation and a quantized student with 40 segments. At seed 2 the original versus shared mean KL was 0.5643325873 versus 0.5643325731. The maximum absolute per-segment difference was 2.24e-7 or less. The smaller unequal-mask case had maximum log-probability difference below 1.71e-6.

At 36 layers, 8 KV heads, head dimension 128 and 16,384 tokens, bf16 K and V occupy 2.25 GiB. Materializing 40 copies would require 90 GiB for these tensors alone. This check keeps one prefix and adds 440 continuation positions. It still creates dense masks and intermediate tensors. Neither total GPU memory use nor runtime on a competition GPU was measured. The reference uses a CPU-only test attention override and the existing synthetic decoder. A deployed solution would need independent fixed rotary parameters at decode and the standard fused prefill path.

The first prediction only sees the common prompt and shared prefix. Omit it when comparing rankings across splits. The P06 result and its original failure criterion remain unchanged.
