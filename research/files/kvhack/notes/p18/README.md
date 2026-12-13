# P18 · Eight short replays in a standalone research encoder

Issue #111. Build into a new directory from an existing per-head v10 pack with a KVzap control. The assets, position format, quantizer, entropy coder and decompressor are unchanged. Only the scoring and allocation policy change. Eight 16-token fragments start at evenly spaced points from the first non-sink position to the last possible start. Every replay begins independently after the full prefix. Temporary hooks accumulate the mass that each prefix key receives from its grouped queries, including the current replay in the causal denominator. Copy no weights. Remove hooks even if a forward fails.

Allocate the original total non-sink row count nearly equally among heads and protect the tail. This differs from the global KVzap allocation. Comparing the two bundled policies will not isolate the scorer alone. The decoder consumes the ordinary retained positions. No replay or model runs during decompression.

    PYTHONPATH=kvhack/tests OMP_NUM_THREADS=1 python -m pytest -q kvhack/notes/p18
    python kvhack/notes/p18/build.py CONTROL_PACK_DIR NEW_RESEARCH_DIR

A generated source file is not a validated competition candidate. Check paired 8B generation, real torch.save bytes, head counts, peaks and timing against the source pack on fresh public prompts before considering deployment.

## CPU integration at 67602ee

All three tests passed. The tiny Qwen3 fixture uses a 523-token synthetic prefix, two layers, three KV heads and two query heads per KV head. The explicit eager-attention reference checks the causal denominator and query grouping. Hook cleanup is checked after both normal return and a forced exception. The original decoder and a fresh derived decoder without a model produced equal tensors. A separate local bf16 check had maximum absolute score error 0.001403 or less. The local Transformers version warns of future deprecation of the cache keyword.

The full-size research pack derived from #94 was 108,703 bytes plus the original 100,763,271-byte asset. Its constructor loaded and the decoder method was inherited unchanged. See [build hashes and scope](https://github.com/Smallfu666/compress-loop/issues/111). No 8B generation or GPU timing was run.

## Matched controls without row reuse

After official #943 missed P95, the original replay derivative remains a structural example. Use the following separate control set for a future paired comparison. The builder requires the exact P08 assets. It verifies the reconstructed KVzap global pack against the complete control digest from #101 before creating a new destination.

    python kvhack/notes/p18/controls.py SOURCE_PACK_DIR NEW_CONTROLS_DIR

Compare kvzap_global with kvzap_equal to isolate the budget allocation. Compare kvzap_equal with replay_equal to isolate scoring. No arm uses row reuse. All preserve .20 total keep, K1.6/V1.5, the original tail and the three-pass side coder. The two derived policies remain untested on the 8B GPU workload.
