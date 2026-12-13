# P22 · Replay-selected precision tiers

Issue #118. The test asks whether squared attention measured during short, question-agnostic replays is a useful ranking for spending precision. P21-R chooses the same 10% of rows for every arm. Flat uses the original step for the body. Both split arms use 0.70 of that step for one fifth of retained body rows per head and 1.125 for the rest. The high-precision indices come from either a random ranking or the sum of squared attention weights across replay segments and grouped query heads. Sinks and the tail do not change. The tier flags are coded once per layer with zlib and included in the archive.

    HF_HUB_OFFLINE=1 python -m pytest -q kvhack/notes/p22
    HF_HUB_OFFLINE=1 python -u kvhack/notes/p22/tiers.py

Run cd3c604 used Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca, P11 records seeds 71/72 and P16 inventory seeds 73/74. Sum token losses over held lines 4,9,14,19,24,29 and divide by the number of scored tokens. Divide summed uncompressed bytes by summed serialized bytes. Never average item ratios.

Complete. CPU rc 0, 2 tests and 24/24 synthetic continuations (484 scored tokens). Flat / random / replay KL 0.783665 / 0.816171 / 0.798939, NLL 3.210042 / 3.262729 / 3.433688. Replay vs flat KL +1.949%, records 0.771448→0.831303, inventory 0.797496→0.762298. Serialized bytes 49202620 / 50139388 / 49983164 (40.3461× / 39.5923× / 39.7161×), replay +1.586%. Worst document 58.84 s including all three arms on CPU. No contest P or GPU timing. This split fails. The reversal across formats might indicate transfer problems with proxy attention, but the mechanism is undetermined.

The test checks the flat archive against P17 for identical size and decoded tensors. It separately checks tier counts, unchanged sink/tail tensors, and a changed body. Changing the quantizer's step can alter the entropy as well as quantization error. This CPU result does not estimate the size or quality of the 8B pack.
