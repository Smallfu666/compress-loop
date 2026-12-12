# P18 · Eight short replays in a standalone research encoder

Issue #111. Build into a new directory from an existing per-head v10 pack with a KVzap control. The assets, position format, quantizer, entropy coder and decompressor are unchanged. Only the scoring and allocation policy change. Eight 16-token fragments start at evenly spaced points from the first non-sink position to the last possible start. Every replay begins independently after the full prefix. Temporary hooks accumulate the mass that each prefix key receives from its grouped queries, including the current replay in the causal denominator. Copy no weights. Remove hooks even if a forward fails.

Allocate the original total non-sink row count nearly equally among heads and protect the tail. This differs from the global KVzap allocation. Comparing the two bundled policies will not isolate the scorer alone. The decoder consumes the ordinary retained positions. No replay or model runs during decompression.

    PYTHONPATH=kvhack/tests OMP_NUM_THREADS=1 python -m pytest -q kvhack/notes/p18
    python kvhack/notes/p18/build.py CONTROL_PACK_DIR NEW_RESEARCH_DIR

A generated source file is not a validated competition candidate. Check paired 8B generation, real torch.save bytes, head counts, peaks and timing against the source pack on fresh public prompts before considering deployment.

## CPU integration at 67602ee

All three tests passed. The tiny Qwen3 fixture uses a 523-token synthetic prefix, two layers, three KV heads and two query heads per KV head. The explicit eager-attention reference checks the causal denominator and query grouping. Hook cleanup is checked after both normal return and a forced exception. The original decoder and a fresh derived decoder without a model produced equal tensors. A separate local bf16 check had maximum absolute score error 0.001403 or less. The local Transformers version warns of future deprecation of the cache keyword.

The full-size research pack derived from #94 was 108,703 bytes plus the original 100,763,271-byte asset. Its constructor loaded and the decoder method was inherited unchanged. See [build hashes and scope](https://github.com/Smallfu666/compress-loop/issues/111). No 8B generation or GPU timing was run.
