# Issue 94 · Reuse selected rows

Keep KVzap's 20% visibility mask. For each head, sort the selected positions by the current token and its two predecessors. The archive stores this order once for the entire prompt, marking token boundaries with a sign bit. Within a group, try the leaders of nested blocks of 64, 8 and 2 occurrences. A two-bit choice for each selected K or V points to one of these or to the row itself. Check a proposed copy against the final quantized source, never a chain of predictions. A copied row has no coded coefficients. Its missing symbols feed zeros to the old context model at both ends. Recover the coefficients before applying the destination's gain and rotary position.

The bound is on squared coefficient error in the standardized head basis relative to coding the same row directly. It does not bound attention or task loss. Sinks and the forced tail are left alone. The order, flags, tables and metadata all count toward the serialized size. No reference stream is added if there are no matches. A 157× target allows 26.09 bits per original 4096-bit KV pair, or 54.4% fewer bytes than 71.6×.

## Checks

From the repo root run `PYTHONPATH=kvhack/tests python -m pytest -q kvhack/notes/reuse`. The synthetic test uses 4,096 positions, 31 token classes, width 8 and head-dependent selection. It checks plain and three-pass context coding in a fresh decoder process, no-ID and unique-token fallbacks, and forced rows. The coefficient test checks one-hop reconstruction and the per-row bound.

For a paired dev screen, use `KVH_AGNOSTIC=1 KVH_MASKMODE=normal python -u kvhack/notes/reuse/screen.py ruler` or `mixed` from the repo root inside an allocation with the team's existing caches and an empty out directory. Use the shared harness without edits. Both compare identity, control, 1.35 and 2.0 error factors at steps 1.6/1.5. RULER uses the plain coder with one 16k item per task at offset 2. Mixed uses the previous-layer, three-pass context coder with side coding, MRCR dev every fourth item and LongBench dev every sixth item. Compute ratios and relative P from totals. Compare the control and each arm within the same screen. The two screens have different coders.

Criteria: require 5% or more savings in pooled archive bytes, no lost correct retrieval or material recall degradation and unchanged selected slots. Even a pass only supports a larger evaluation. Local dev performance does not establish official P.

## Public dev results

Job 1020782 on H200 tested 13 RULER 16k prompts with the plain coder. Control, 1.35 and 2.0 reached 64.090×, 73.600× and 78.973× at P88.696. On H100 job 527032 the three-pass 2.0 arm lost two MRCR hits and was rejected. The tighter 1.35 arm saved 1.44% on those 13 mixed prompts and preserved all item scores.

Job 527045 ran only the missing three-pass 1.35 RULER arm on H100. Its code and asset SHA256 prefixes match the mixed arm (a10c56facd33 and 190b6691ecfc). For RULER use the cached c30_side control with the same assets and side coding. The original c29_pass3 comparison gives 73.321× and the same control predictions. Check prompt hashes, revision, protocol and cache sizes when combining runs.

| Slice | Items | Control | Reuse 1.35 | Bytes saved | Containment P, both | Max reuse time |
|---|---:|---:|---:|---:|---:|---:|
| RULER 16k | 13 | 73.541× | 85.026× | 13.508% | 88.696 | 11.85 s |
| MRCR | 6 | 70.721× | 72.031× | 1.819% | 66.667 | 27.24 s |
| LongBench | 7 | 74.636× | 75.527× | 1.179% | 100.000 | 15.29 s |
| Total | 26 | 73.341× | 80.504× | 8.898% | 86.857 | 27.24 s |

The total size fell from 712,648,874 to 649,234,730 bytes. All 26 scores and kept fractions matched control (15.2/17.5). RULER accounts for 94% of saved bytes. Three of 13 tight predictions differed between plain H200 and three-pass H100, so the real-device runs do not establish bitwise equivalence. The CPU test compares the same input on the same backend. This is a provisional rate improvement. The pooled P misses 95 and neither official quality nor 5090 latency is established.

Recompute with `python kvhack/notes/reuse/compare.py PLAIN_JSONL MIXED_JSONL R16_TIGHT_JSONL C29_OUT C30_OUT`. The first two inputs are the paired records from 1020782 and 527032, the third is the 527045 output, and the last two are cached control directories.
