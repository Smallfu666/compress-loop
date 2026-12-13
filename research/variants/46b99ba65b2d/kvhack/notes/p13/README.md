# P13: fit the denominator summary on context-derived replay proxies (CPU, Qwen3-0.6B)

**Why.** In P11 (#104), the summary worked when it was fitted on queries like the future ones (−30% output SSE),
but failed when fitted on the compressor's last-64 window (×1.28). P13 asks whether proxy queries derived from the
context alone remove that mismatch.

**Proxies.**
- 8 segments of 16 prefix tokens, at evenly spaced starts from token 4 to P−16.
- They are chosen by position only: never by content, task or answer, and the compressor never sees a lookup or its
  template.
- Each segment is replayed on its own after the full prefix with the original model, at compress time only.
- Their queries fit the summary exactly as P11's fit did: a ridge key, a mass-weighted value, and the count.
- The decoder only expands the summary; it needs no model.

**Fixed as in P11:** 4 sinks, the last 64 prefix rows, keep .10 by window attention mass. Summaries are stored as
fp16 and read back before scoring. Ridge λ is fixed.

**Arms**, on held lookup lines (none used for any choice):
- A: drop;
- B: mean summary;
- D15: 15 more ordinary rows, the bytes of an fp16 summary at 35.6 B per row;
- R: replay-fitted summary.

**Data:** seeds 21, 22 and 23, fixed in advance. Each has a synthetic records-and-filler prefix and 30 lookup lines,
all held. Every line is replayed alone after the full prefix.

**Reported:** extra proxy tokens per item (128), and the CPU time of the prefix and proxy forwards. The compress
overhead on Qwen3-8B is not known from this run.

## Pre-registered gate (pooled held lines, seeds 21–23)

R must satisfy all four:
1. output SSE ≤ 0.85 × A;
2. output SSE < B;
3. output SSE < D15;
4. logZ SSE ≤ A.

Otherwise: no expansion. Attention-level diagnostic only, no P.

## Reproduce

    python kvhack/notes/p13/p13.py --out p13_seeds21-23.jsonl
    pytest kvhack/notes/p13/test_p13.py

The test needs `kvhack/notes/p11` next to it.
