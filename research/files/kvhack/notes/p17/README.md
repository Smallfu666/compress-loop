# P17 · Remove the per-head channel mean before scalar quantization

Issue #110 isolates the codec effect on the four fixed synthetic prefixes and three selection masks from #109. Use each mask three times. First retain the unquantized float32 rows. Then compare the P16 codec and a centered variant, reloading both complete torch.save archives before decoding. The latter records two FP16 mean vectors per layer and KV head. It subtracts the channel means from selected non-sinks before computing the quantizer's RMS scales. Restore in the pre-RoPE basis and rotate each reconstructed key at its original position.

The primary comparison uses T. Require at least 10% lower whole-model teacher KL and improvement on both document formats, no higher continuation NLL and at most 5% additional bytes. R and F are diagnostic. Check all uncentered sizes and KL against #109 before interpreting. The original selection budgets, data generator, tokenization and scoring are unchanged. This is a small-model validation; the official solution is unaffected.

    OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m pytest -q kvhack/notes/p17
    OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -u kvhack/notes/p17/paired.py

## First result and additional control

Run ae2e959 replicated all 12 P16 archive sizes and the per-line scores. The T mean offset cut KL by 71.09% but increased bytes by 7.38%, above the 5% limit. The competition codec already uses centering over all non-sinks. To avoid mistaking the benefit over an uncentered control for a competition improvement, run a scope comparison on the same four synthetic documents. Only the mean estimation population changes. Keep the existing post-selection RMS and packed representation. Report all three selectors, without choosing a configuration on these samples.

    OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -u kvhack/notes/p17/scope.py

## Matched scope result

e2fafb7 completed all 24 continuations. Across both runs the total raw KV size is 1,987,084,288 bf16 bytes per arm. The T, R and F selectors are trailing attention mass, replay attention mass and replay deletion sensitivity. The complete results are in [issue #110](https://github.com/Smallfu666/compress-loop/issues/110).

| Selector | Unquantized KL | Uncentered KL | All non-sink mean KL | Kept mean KL | All non-sink bytes | Kept mean bytes |
|---|---:|---:|---:|---:|---:|---:|
| T | 1.07201 | 3.66030 | 1.06657 | 1.05836 | 49,194,364 | 49,777,788 |
| R | 0.70124 | 3.63899 | 0.81487 | 0.77787 | 49,341,628 | 50,106,876 |
| F | 0.67022 | 3.82975 | 0.87097 | 0.84945 | 49,474,812 | 50,275,580 |

Using only the retained rows lowered KL slightly relative to all non-sinks but increased bytes and target NLL in all three cases. Keep the existing all-non-sink mean. With that centering, replay mass R lowered KL versus T on all four documents, 23.60% pooled, at 0.30% more bytes. R and T have yet to be compared against the competition KVzap baseline. The documents were reused across these checks, so the observation requires independent replication.
