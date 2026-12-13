# c26. Lossless packing of k16v15 archives

## Decision before the run

Submit int+pack2 only if every item in `mrcr r16 r8 r4` has identical prediction text and scores to plain k16v15, including MRCR difflib, the pooled ratio strictly exceeds 64.46 × 1.002 = 64.58892, and the largest per-item sum of compression and decompression time on RULER 16k is at most 15 seconds on H200. Require complete matched item sets, hashes, protocols and original sizes for all three arms. A failure or incomplete run rules out submission. Only a person submits.

Starting from the reported c25 ratio of 63.39, the target requires more than 1.856% fewer archive bytes on a comparable item mix. The ceiling for this experiment is the sum of the mask, rANS tables, and removable serialization overhead. The 1.9% mask share was measured at K 2.0 / V 2.0. The byte probe supplies the k16v15 denominator and ceiling before the benchmark.

## Method

Run `bash kvhack/tools/loop_c26.sh` from the repository root in an existing H200 allocation with cached data. Set `KVH_PRED_WEIGHTS` to the c25 VK independent weights. The launcher reuses the two packed probe controls for sbench. Both use KVzap keep 0.20, head_all KLT, K 1.6 / V 1.5, and a 128-token tail at half step.

For each control, the probe takes the first dev2 item for niah_single_1 and vt at both 4k and 16k, followed by the first two MRCR dev items. It captures the encoder's return value during the harness's question-agnostic prefill and serializes it to memory exactly as the harness does. v10 interleaves K, V, body and tail in one logical rANS stream. Its words and escapes form the payload. The final state of each lane and the shared freq, alpha and used tensors form the header. The scalar symbol count belongs to pickle overhead. The per-item JSONL records all six tensor sizes, the number of lanes and tensors, and every side stream. Pickle/ZIP overhead is the serialized size minus all tensor nbytes, including the step header and any predictor overflow in the tensor total.

Pack2 changes the archive after v10 has produced its tensors. The binary mask coder omits a verified all-kept tail and partitions each row into tiles of up to 512 tokens. It fits two binary rANS probabilities per row, conditioned on the preceding bit. When it lowers the estimated bit cost, a row codes its XOR with the previous row. The archive uses the original bitmask whenever the complete coded representation would be as large. One uint8 storage holds the tensor bytes, a compressed directory of shapes and scalar fields, and the directory length. The decoder restores typed views. The original coefficient rANS states, words and escapes retain their exact bytes.

The probe serializes three successive variants of each captured archive to measure the incremental savings from the mask, one storage, and compact tables. The packer reads the integer control's pooled serialized sizes and selects the smallest complete layout. A tie favors the simpler layout. Within an item, DEFLATE of the original frequency table, alphabet and used flags must save at least one 64-byte ZIP alignment block, including the changed directory and padding. The probe verifies a strictly smaller serialized archive on each item that takes that path. It also compares decoded K, V and mask bytes with the control on all six items per arm. The resulting standalone file carries the layout decision. Probe timings are excluded from sbench.

On the CPU fixture, explicit `KVH_PACK2=0` matched the serialized archives from c25 commit `9f674cd` with both plain and integer prediction. Isolated encoder and decoder processes restored the plain k16v15 K, V and mask bits with pack2 enabled in both modes.

## Real-item measurements

The run fills this table from `out/c26_bytes.jsonl` and logs pooled totals in `out/c26_bytes.log`. Each percentage uses that arm's total serialized archive bytes as its denominator.

<!-- bytes begin -->

| k16v15 probe | Plain | Integer predictor |
|---|---:|---:|
| Items / archive bytes | pending | pending |
| rANS words + escapes | pending | pending |
| rANS final states | pending | pending |
| rANS freq + alpha + used | pending | pending |
| Keep mask | pending | pending |
| Sinks | pending | pending |
| Means / scales | pending | pending |
| Row norms (rn) | pending | pending |
| Other tensors | pending | pending |
| Pickle/ZIP overhead | pending | pending |
| Tensor count per item | pending | pending |
| Bytes saved by mask / one storage / compact tables | pending | pending |

<!-- bytes end -->

## Benchmark

Pool by dividing total original bytes by total archived bytes across all four shards. The gate log records each arm's maximum RULER 16k compression time, decompression time, and paired sum. The paired maximum determines the time gate.

<!-- benchmark begin -->

| Arm | Pooled original / archived bytes | Pooled ratio | Max 16k compress + decompress |
|---|---:|---:|---:|
| Plain | pending | pending | pending |
| Integer predictor | pending | pending | pending |
| Integer predictor + pack2 | pending | pending | pending |

Item equality and submission decision are pending.

<!-- benchmark end -->
