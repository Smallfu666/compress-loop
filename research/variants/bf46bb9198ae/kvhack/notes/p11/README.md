# P11: restore the evicted rows' softmax denominator with one summary per KV head (CPU, Qwen3-0.6B)

**Idea.** Inspired by Latent Compaction (2610.20582), without training. Different from #20, which adds evicted V to
their nearest kept row.

Each (layer, KV head) keeps one extra K/V summary. The decoder writes it `count` times, `count` being the number
of evicted rows, so the cache stays ≤ n. Repeating a row c times is the same as one row with logit + log c, so the
decoder needs no bias and no model. The test checks this equality.

**Arms**, all on the same kept rows (4 sinks, the last 64 prefix rows, then the highest attention mass from those
64 window queries, keep ≈ .10 per KV head):

| arm | evicted rows become |
|---|---|
| A | nothing (dropped) |
| B | mean K, mean V |
| **C** (primary) | k: ridge fit of q·k/√d ≈ logsumexp(evicted logits) − log(count) over the 64 window queries the compressor already has; v: evicted V weighted by those queries' attention mass |
| Cf (secondary) | as C, fitted on the fit lines' queries |
| D1 | one more ordinary kept row per head (the same row count as a summary) |
| D15 | 15 more ordinary rows per head: the bytes of an fp16 summary (514 B) at the codec's measured 35.6 B per kept row (P08 control, keep .20) |

Summaries are scored after an fp16 round trip.

**Data and model:**
- Pretrained Qwen3-0.6B (revision c1899de2), local files only, CPU, 2 threads, float32.
- 4 synthetic documents (seeds 1–4): 60 records of name, city and code separated by filler (the prefix), then 60
  lookup lines that restate facts from the records.
- Each line is replayed on its own after the shared prefix, so it sees the prefix and itself only.
- Lines are grouped by index mod 5: fit 0–2, gate 3, held 4.
- Selection and C use only prefix data. Held lines never influence a choice; the test checks this.
- **Measured:** for every query of every line, every layer and every query head, the attention output and log-normaliser
  against the uncompressed prefix. SSE is pooled.

## Pre-registered (before the real run)

**Expansion gate**, on held lines pooled over the 4 documents. All three must hold:
1. C output SSE ≤ 0.9 × A;
2. C logZ SSE ≤ A logZ SSE;
3. C output SSE < D1 output SSE.

**Bytes question:** C must also beat D15 for an fp16 summary to be worth its bytes. If it does not, a summary pays
only if it is coded like an ordinary row.

**Checks:** the uncompressed arm is exactly 0; the held-line perturbation test passes. Fit and gate are reported
only, and nothing is tuned: ridge λ = 1e-3·tr(XᵀX)/d is fixed.

**Limits:**
- Queries come from the uncompressed teacher-forced model. This is an attention-level diagnostic, not generation
  and not P.
- 0.6B is not 8B.
- The bytes per row come from the 8B codec at keep .20.

## Reproduce

    python kvhack/notes/p11/p11.py --out p11.jsonl
    pytest kvhack/notes/p11/test_p11.py

## Result (7bdb88e, local CPU, 2 threads; 430 s, peak 3.0 GB; `p11_seeds1-4.log`, per-seed `p11_seeds1-4.jsonl`)

SSE relative to A (drop), pooled over 4 documents. Keep is 0.0998–0.1002.

| arm | held output | held logZ | gate output | fit output |
|---|---|---|---|---|
| A drop | 1 | 1 | 1 | 1 |
| B mean | 0.901 | 0.877 | 0.899 | 0.903 |
| **C** window-fitted | **1.275** | **1.799** | 1.304 | 1.276 |
| Cf fit-line-fitted | 0.695 | 0.071 | 0.706 | 0.695 |
| D1 +1 row | 0.997 | 0.997 | 0.998 | 0.998 |
| D15 +15 rows (fp16 summary bytes) | 0.964 | 0.966 | 0.962 | 0.964 |

The uncompressed arm is exactly 0 everywhere. The fp16 summaries cost 115,136 B, about 6.1% of the kept-row bytes.
Per seed, every number is within ±0.07 of the pooled value, and the ordering is the same in all four seeds.

**Pre-registered outcome:** the gate fails. C, the window-fitted summary, is *worse* than dropping: output SSE ×1.28,
logZ ×1.80.

**Observed:**
- The window queries at the end of the prefix do not predict the lookup lines' scores of the evicted rows. A
  least-squares key fitted on them extrapolates badly.
- With queries of the same kind as the held lines (Cf), the same summary cuts output SSE by 30% and logZ SSE by
  93%. So the representation can work; the query proxy is what fails.
- The plain mean (B) needs no queries and gives −10% output and −12% logZ. That beats spending the same bytes on 15
  more rows (−3.6%). It was not the pre-registered primary arm, so it is descriptive.

**Suspected cause** (not tested): window queries come from the prefix's last 64 tokens (filler and records). The
lookups ask about the records in a different template, so the score target differs.
