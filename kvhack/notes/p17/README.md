# P17 · Remove the per-head channel mean before scalar quantization

Issue #110 isolates the codec effect on the four fixed synthetic prefixes and three selection masks from #109. Use each mask three times. First retain the unquantized float32 rows. Then compare the P16 codec and a centered variant, reloading both complete torch.save archives before decoding. The latter records two FP16 mean vectors per layer and KV head. It subtracts the channel means from selected non-sinks before computing the quantizer's RMS scales. Restore in the pre-RoPE basis and rotate each reconstructed key at its original position.

The primary comparison uses T. Require at least 10% lower whole-model teacher KL and improvement on both document formats, no higher continuation NLL and at most 5% additional bytes. R and F are diagnostic. Check all uncentered sizes and KL against #109 before interpreting. The original selection budgets, data generator, tokenization and scoring are unchanged. This is a small-model validation; the official solution is unaffected.

    OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m pytest -q kvhack/notes/p17
    OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -u kvhack/notes/p17/paired.py

## First result and additional control

Run ae2e959 replicated all 12 P16 archive sizes and the per-line scores. The T mean offset cut KL by 71.09% but increased bytes by 7.38%, above the 5% limit. The competition codec already uses centering over all non-sinks. To avoid mistaking the benefit over an uncentered control for a competition improvement, run a scope comparison on the same four synthetic documents. Only the mean estimation population changes. Keep the existing post-selection RMS and packed representation. Report all three selectors, without choosing a configuration on these samples.

    OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -u kvhack/notes/p17/scope.py
