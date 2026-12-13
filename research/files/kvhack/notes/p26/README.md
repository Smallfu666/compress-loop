# P26 · new prefix writers (#122)

The frozen encoder writes a new, shorter memory from text or embeddings. No access to questions at compression. All arms have four exact anchors and the same real 3-bit payload with fp16 scales per 32 components. The decoder sees only the serialized archive.

## Screen

Run `python kvhack/notes/p26/loop.py <new-file>` in a cached CPU environment. Full Qwen3-0.6B scored only 3/12 on synthetic seeds 101 and 102. The four writers got zero at 130.382×. No promotion to seeds 103/104. This reference is too weak for a decision.

## Public paired generation

310baa3c4df393a0456646b7ada98fdc93c176d9, solution c82f460 unchanged, harness blob 28a587d. Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218, KVH_AGNOSTIC=1 KVH_MASKMODE=normal, no other codec env. RULER public 24adceac/c32, seed kvh, skip 2 per task 2, indices [0,8,14,22] at each of 4096,8192,16384. SHA256 of newline-joined item hashes 655962620f272b310ce6ad543bd9e1fdbdaef6a3e4647c33faeb0554f748563f. Compare to cached same-hash c32 identity + c30_side. Arms recent/rewrite/soft/readout, identical 3-bit archive. No tuning on official items.

H200 job 1023356 completed 48/48, both rc 0, 169 s in the job marker. torch 2.11.0+cu128, transformers 4.57.6. Independent hash, reference, answer and containment checks passed. Full 12/12, prior c30_side 10/12. Each writer 16,074,473,472 / 124,675,980 = 128.9300×. Recent 2/12 (P16.67), novelty rewrite 4/12 (P33.33), soft pooling 0/12, readout 4/12 (P33.33). Worst total seconds 5.219 / 4.931 / 4.170 / 5.234, max peak 21.20 GiB. For the 8 actual 4k–16k lengths, P12.5/37.5/0/37.5 at 128.836×. All 3 shorter items and one longer item included in totals. Rewrite and readout retain all three single-key hits but zero on multikey and multiquery. None pass. Hypothesis: a short untrained prefix omits key-value associations. No causal attribution from 12 items.

Reproduce with `bash kvhack/notes/p26/offline.sh` on a compatible offline GPU setup. Results are public diagnostics. Stop these four untrained variants.
