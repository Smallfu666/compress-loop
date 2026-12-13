# P20 · Longer rANS lanes, same decoder

[Experiment #115](https://github.com/Smallfu666/compress-loop/issues/115) and [official slot #985](https://github.com/Smallfu666/compress-loop/issues/16#issuecomment-7654097406). Use the independent no-reuse control from [P08](https://github.com/Smallfu666/compress-loop/issues/101). Build into a fresh directory. The builder checks both input hashes and changes one expression in the generated encoder.

    python kvhack/notes/p20/build.py CONTROL_DIR LONGER_DIR
    python kvhack/notes/p20/check.py CONTROL_DIR LONGER_DIR
    python kvhack/notes/p20/symbols.py CONTROL_DIR LONGER_DIR

## Why this can save bytes

The context coder sorts visits into symbol queues and interleaves the flattened queue across independent rANS states. Using 3072 instead of 1024 symbols per lane reduces the number of initial states that must be transmitted. Each state is still a 32-bit integer, with unchanged normalization, table frequencies, and 16-bit output words. The decoder infers the stride from the length of the state vector. Each decoded lane returns to its fixed starting value and the decoder checks that all words and all queue entries were consumed.

The byte savings are limited to stream overhead. Longer lanes increase the number of sequential iterations. Check wall time separately. The competition solution has the same control scorer, position masks, steps, symbols and decoder code. As with the control, a separate model prefill on different hardware may still introduce numerical differences.

| File | Bytes | SHA256 |
|---|---:|---|
| Control compress.py | 105092 | ff5c012e66c34e48c564992327f8a2c4320e790848234c2ca7f33757b8db69b3 |
| Longer compress.py | 105092 | 6c26c44c98ebe2a35b5c0cd26ec4e10523e565d079560bb40b7b9f1848ee0ffb |
| Shared assets.pt | 100763271 | 190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8 |

## Reproduction controls

P08 packs the all-head KLT and KVzap with the previous-layer predictor and c29 temporal fit. Freeze KVH_KEEP=0.2 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_TAIL=128 KVH_TAILSTEP=0.5 KVH_SCORE=kvzap KVH_PRED=ctx KVH_CTX_BUCKETS=16 KVH_CTX_PASSES=3 KVH_SIDE=1 KVH_PACK2=1 KVH_REUSE=0, all remaining defaults including disabled V shrinkage. Same controls as #101.

At 5a1036e the complete synthetic bf16 CPU archives at n=4,257,4096 totaled 15,252,539 bytes for control and 15,150,331 bytes for longer lanes. K, V and masks were identical by shape, dtype and byte digest in fresh decoder processes. At ffae105 the P08 decoder recovered all 14 symbol-stream tests, including int16 escapes and uneven final visits across chunk boundaries.

The CUDA-only probe at 659df6c runs from the repository root.

    KVH_SIDE=1 KVH_CTX_BUCKETS=16 python kvhack/notes/p20/stress.py

Job 1022990 on H200 exited 0. All symbols matched in both cases. At 235,929,672 synthetic symbols the raw streams shrank from 53,820,140 to 53,359,942 bytes. Encode + decode + exact checks increased from 0.439 to 1.088 s. These counts exclude full-archive side streams and use no model.

For the public paired screen use two directories called control and longer in kvhack/, the same offline environment as #101, and an empty sibling out directory. Run from kvhack/ with KVH_AGNOSTIC=1 KVH_MASKMODE=normal python notes/p20/gpu.py. The driver reuses one prefill for both encoders and checks two independent decoder outputs before any generation. The recorded shared item duration includes both codecs and checks. The per-arm times include save and omit the candidate reload. Compare raw containment and item hashes to c32 and compare the control to c30_side and P08.

## Final paired 8B check

a310aa3acfaedf5603d931ec079cf9fb7380e5e3 (solution + harness, harness blob 28a587d). Qwen3-8B frozen P08 control ff5c012e66c34e48c564992327f8a2c4320e790848234c2ca7f33757b8db69b3, assets 190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8. KVH_AGNOSTIC=1 KVH_MASKMODE=normal KVH_KEEP=0.2 KVH_STEP_K=1.6 KVH_STEP_V=1.5 KVH_TAIL=128 KVH_TAILSTEP=0.5 KVH_SCORE=kvzap KVH_PRED=ctx KVH_CTX_BUCKETS=16 KVH_CTX_PASSES=3 KVH_SIDE=1 KVH_PACK2=1 KVH_REUSE=0 KVH_VSHRINK=0, others frozen defaults. Vary only 1024 vs 3072 symbols/lane. Model b968826d9c46dd6066d109eabc6255188de91218, RULER 24adceac dev2 (seed kvh, skip 2, per-task 2, indices 1 and 17 in each of 16384/4096/8192); public bench2 MRCR dev [2,18], LB dev [3,15] matching #101/c32. SHA256 of newline-joined item hashes f90f5a0dedea86bf43b00c4123f57bd0669f72d5386d6bb9af527c948740eec1. One generation after both archives match at every layer. Time metric per codec includes save, excludes the paired correctness check.

NCHC5 527278, 1 H200, torch 2.11.0+cu128 transformers 4.57.6. Completed 10/10 with both rc 0 and matching source/asset SHA256. All restored K, V and masks bit-exact between the two arms. Old cached controls also matched the paired control size and prediction on 10/10. 13,307,166,720 original bytes, 192,858,714 → 191,085,658 bytes, 68.9996× → 69.6398× (−0.9194%). Max codec 2.548 → 2.888 s, max paired total 17.588 s. Containment totals 6/6 (local P100), entirely RULER. MRCR and LB each have zero reference denominator in this small panel. This passes the storage goal only. Board #985 scored 72.5246× P90.4271, below 95, cause of the difference vs #758 unknown. End the stream-layout track.
