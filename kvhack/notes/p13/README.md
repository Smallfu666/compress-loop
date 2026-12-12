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

## Result (local CPU, 2 threads; 176 s for 3 seeds, rc 0; `p13_seeds21-23.log`, per-seed `p13_seeds21-23.jsonl`)

SSE relative to A on held lookup lines (30 per seed, none seen by the compressor):

| seed | B out / logZ | D15 out / logZ | **R out / logZ** | prefix + proxy forward |
|---|---|---|---|---|
| 21 | 0.889 / 0.867 | 0.964 / 0.970 | 0.825 / 0.800 | 10.5 s |
| 22 | 0.907 / 0.880 | 0.969 / 0.974 | 0.890 / 0.774 | 9.2 s |
| 23 | 0.903 / 0.870 | 0.965 / 0.965 | 0.897 / 0.793 | 10.1 s |
| pooled | 0.900 / 0.873 | 0.966 / 0.970 | **0.870 / 0.789** | |

The uncompressed arm is exactly 0.

**Pre-registered outcome: fails condition 1.** R's output SSE is 0.870 × A, against a bar of 0.85. It passes the
other three: R < B (0.900), R < D15 (0.966), and logZ 0.789 ≤ 1. No expansion.

**Observed:**
- Replay proxies fix most of P11's mismatch: the window fit made output SSE ×1.28 worse, replay makes it 0.87.
- The gain over the query-free mean is small (−3% output), larger on logZ (−9%).
- The variance across seeds is about the size of that gain: seed 21 alone would pass, seeds 22–23 would not.

**Cost:** 128 extra proxy tokens per item, each attending to the whole prefix. On 0.6B CPU, the prefix and proxies
forward together in about 10 s; the proxies are about 5% of the prefix tokens. The compress overhead on 8B is not
known.

**Suspected limit** (not tested): 8 fixed segments sample the records only sparsely. The lookups ask about specific
records, so the fit still misses how they weight the evicted rows.
