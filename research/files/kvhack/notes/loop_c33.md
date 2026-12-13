# c33 · Lossless coding with K row restoration

Compare the three-pass previous-layer coder with plain k16v15 at the same keep and with K row restoration enabled in both arms. The plain arm supplies the reference cache and generated output for its keep.

## Decision rule

A full-coder arm is usable only if every item's generated output and decoded K, V and mask are identical to the paired plain krow arm, its assets.pt is at most 100 MiB, and the maximum same-item compression plus decompression time on the 16k H200 shard is at most 15 seconds. Measure all of MRCR dev and RULER dev2 at 16k, 8k and 4k. Report the sum of original bytes divided by the sum of serialized archive bytes for each arm and keep.

## CPU check

The CPU fixture has 2 layers, 3 heads, width 8, 2,048 tokens, 4 sinks and a forced 128-token tail. It uses k16v15, a head basis and a previous-layer predictor with 16 buckets and three passes. The previous-layer and temporal weights are fitted on six 257-token fake windows. The evaluation cache uses separate seeds. One selected body key per head is zero to exercise the signed −128 norm code.

At each keep, both the archive-table configuration and the parametric configuration with side coding were packed and run with encoding and decoding in separate processes. Both reproduced every byte of plain krow's decoded K, V and mask. The checks also matched the selection mask, the forced tail and every signed K norm code in order. The number of K norm bytes before coding was exactly the number of selected body rows, and there was no V norm payload.

The previous side encoder stored the K norm tensor raw. With `KVH_SIDE=1`, v10 now tries its Huffman-only DEFLATE coder on each signed row-norm stream and keeps the shorter representation. The tensor dtype identifies the format. A uint8 tensor carries compressed bytes, an int8 tensor carries raw codes and fp16 carries head gains. The short-stream test exercised the raw fallback alongside V head gains. The 726, c28 and c29 archive fingerprints passed, as did the pre-change c30 fingerprints for side only, param only and both with norm restoration off.

Each row below compares the same parametric model and side settings before and after adding norm coding. Whole archive bytes include torch.save framing and padding.

| Keep | Raw K norm bytes | Coded K norm bytes | Whole archive before | Whole archive after |
|---:|---:|---:|---:|---:|
| 0.18 | 1,440 | 737 | 12,137 | 11,433 |
| 0.16 | 1,194 | 619 | 11,177 | 10,601 |
| 0.14 | 949 | 496 | 10,217 | 9,705 |
| 0.12 | 704 | 373 | 9,321 | 8,937 |

The four fake archives saved 2,062 of 4,287 norm bytes and 2,176 of 42,852 serialized bytes. Reproduce the current byte counts with `python -m pytest -p no:cacheprovider -q -s kvhack/tests/test_v10_ctx5.py`. The v10, packer, DPCM probe and rANS suites passed all 184 tests.

## H200 run

From the repo root in an H200 allocation, set `KVH_STORE`, `KVH_DATA`, `KVH_C28_WEIGHTS` and `KVH_C29_TEMPORAL`, then run `bash kvhack/tools/loop_c33.sh`. The runner uses the cached MRCR dev file under `SB_DATA2` or `kvhack/data`. Set `C33_PARAM=1` for the parametric model and `C33_SIDE=1` for side coding. Both switches default to zero.

The driver runs both arms through the question-agnostic harness on each item of the four shards. It compares the actual decoded tensors after the timed harness calls, along with generated text and scores. Each invocation writes its own packed arms, per-keep item logs and board.log under a fresh `out/c33.*` directory. Each keep gets its own pooled ratios, asset sizes, 16k timing maxima and usability decision.

CPU driver fixtures packed all eight arms with the switches off and again with both on. The gate accepted a simulated 15-second paired maximum when the separate maxima occurred on different items. It rejected a changed mask, a changed prediction, a 15.0001-second item and a 100 MiB + 1 byte asset in separate comparisons. H200 measurements and real-item decisions are pending.
