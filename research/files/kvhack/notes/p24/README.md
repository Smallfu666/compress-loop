# P24 · Full-length KV dictionaries fitted inside one prompt

The single-file codec in kvhack/solutions/v24.py uses no assets and never loads a model on decode. It saves the first four positions exactly. For the rest, it removes key rotation, subtracts per-channel means and balances K and V by their RMS. Per layer and KV head, it runs three nearest-centroid passes on the joint vector with regularly spaced seeds. The dictionary size is floor((length−4)/48) with a minimum of one. Up to a quarter of its entries, capped at 32, are reserved for recent rows. Earlier positions receive fixed-width addresses. Centroid components use three bits with one fp16 step per kind and centroid. The archive includes every index, scale, mean, sink and code. Decoding gathers the pair for each position and restores its own rotary phase.

## Reproduce

    python -m pytest -q kvhack/notes/p24
    python kvhack/notes/p24/rate.py
    HF_HUB_OFFLINE=1 python kvhack/notes/p24/diagnose.py

The isolated decoder, position math and packing checks passed 14/14. The shape probe fits one synthetic head group and serializes all 36 layers with fully counted storage. At n=4096,8192,16384 it measured 148.504×, 151.285× and 152.353×. Use the actual H200 run for full-model numbers.

The CPU diagnostic at 3b969d2 used Qwen3-0.6B on synthetic seeds 91 and 92. Against the original bf16 cache, the full dictionary produced KL 1.6384. Keeping exact values but using dictionary keys yielded 1.6296. Keeping exact keys but using dictionary values yielded 0.6160. These hybrid diagnostics require access to uncompressed tensors. They are unsuitable for submission.

## Public 8B generation

Run bash kvhack/notes/p24/offline.sh from a committed checkout in an allocation with the team's offline data and out/ directory. The driver loads encoder and decoder separately. The frozen body of the codec is the same as c87a7f3.

6d4591481c2966c4932a8e243acee1aa4c62ba53, solution c87a7f3 unchanged, harness blob 28a587d. Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218, KVH_AGNOSTIC=1 KVH_MASKMODE=normal, no other codec env. RULER public 24adceac/c32, seed kvh, skip 2 per task 2, indices [0,8,14,22] at each of 4096,8192,16384. SHA256 of newline-joined item hashes 655962620f272b310ce6ad543bd9e1fdbdaef6a3e4647c33faeb0554f748563f. Compare to cached same-hash c32 identity + c30_side. No tuning on official items.

H200 1023178, exit marker and inner rc 0, 59 s, torch 2.11.0+cu128 / transformers 4.57.6. Complete 12/12 public RULER items matched by identity, task, hash, lengths, protocol, raw bytes and answers. Full / c30_side / P24 containment 12 / 10 / 1, P100 / P83.333 / P8.333. Raw 16074473472 bytes, c30_side 227725676 (70.5870×), P24 105842028 (151.8723×). 4k / 8k / 16k P24 143.13× P0 / 153.02× P25 / 153.38× P0. Worst complete item 4.990 s, codec 0.245 s, peak 20.76 GiB. Retained all positions yet 0/9 needle items passed. Reject. Reduced key discrimination is a hypothesis supported by the separate 0.6B diagnostic, not an established causal finding on 8B.

Do not infer P from the representation's bit budget. The official submission before this experiment was P20 and did not use this architecture.
