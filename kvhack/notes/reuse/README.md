# Issue 94 · Reuse selected rows

Keep KVzap's 20% visibility mask. For each head, sort the selected positions by the current token and its two predecessors. The archive stores this order once for the entire prompt, marking token boundaries with a sign bit. Within a group, try the leaders of nested blocks of 64, 8 and 2 occurrences. A two-bit choice for each selected K or V points to one of these or to the row itself. Check a proposed copy against the final quantized source, never a chain of predictions. A copied row has no coded coefficients. Its missing symbols feed zeros to the old context model at both ends. Recover the coefficients before applying the destination's gain and rotary position.

The bound is on squared coefficient error in the standardized head basis relative to coding the same row directly. It does not bound attention or task loss. Sinks and the forced tail are left alone. The order, flags, tables and metadata all count toward the serialized size. No reference stream is added if there are no matches. A 157× target allows 26.09 bits per original 4096-bit KV pair, or 54.4% fewer bytes than 71.6×.

## Checks

From the repo root run `PYTHONPATH=kvhack/tests python -m pytest -q kvhack/notes/reuse`. The synthetic test uses 4,096 positions, 31 token classes, width 8 and head-dependent selection. It checks plain and three-pass context coding in a fresh decoder process, no-ID and unique-token fallbacks, and forced rows. The coefficient test checks one-hop reconstruction and the per-row bound.

For a paired dev screen, use `KVH_AGNOSTIC=1 KVH_MASKMODE=normal python -u kvhack/notes/reuse/screen.py ruler` or `mixed` from the repo root inside an allocation with the team's existing caches and an empty out directory. Use the shared harness without edits. Both compare identity, control, 1.35 and 2.0 error factors at steps 1.6/1.5. RULER uses the plain coder with one 16k item per task at offset 2. Mixed uses the previous-layer, three-pass context coder with side coding, MRCR dev every fourth item and LongBench dev every sixth item. Compute ratios and relative P from totals. Compare the control and each arm within the same screen. The two screens have different coders.

Criteria: require 5% or more savings in pooled archive bytes, no lost correct retrieval or material recall degradation and unchanged selected slots. Even a pass only supports a larger evaluation. Local dev performance does not establish official P.
