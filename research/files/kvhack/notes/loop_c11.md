# c11 · Kept-row importance and conditional symbol entropy

The reference is k20v20, with a head basis, keep 0.20 and K/V steps 2.0/2.0. The supplied paired dev results are RULER156 P 96.67, LongBench39 P 120.5 and ratio 79.7×. Reaching 127× on the same input would require removing 37.2% of the serialized bytes. This round tests whether the reference spends too many bits on low-importance kept rows and measures the separate opportunity to code identical symbols more cheaply.

## How much score spread pays for two steps?

In the Phase 1 approximation, a kept token with attention weight $a$ costs $D \propto a^2 c\,2^{-2b}$. Multiplying its step by $m$ changes the rate by $-\log_2 m$ bits per coefficient and multiplies its distortion by $m^2$. Assume comparable $c$ within a layer and head, and let $s$ be the KVzap score used as a proxy for $a$. Define $R=E[s^2\mid\mathrm{high}]/E[s^2\mid\mathrm{low}]$ over the kept body rows. These are means of squares. If $c$ varies materially by tier, the model needs means of $a^2c$ instead.

For high-tier fraction $f$, the ratio of split to uniform **body distortion** is

$$
\frac{D_{\rm split}}{D_{\rm uniform}}
=\frac{f R m_{\rm hi}^2+(1-f)m_{\rm lo}^2}{fR+1-f}.
$$

The predicted fractional change is this ratio minus one. First-order rate neutrality requires $m_{\rm lo}=m_{\rm hi}^{-f/(1-f)}$. For $m_{\rm hi}<1<m_{\rm lo}$, distortion falls when

$$
R>\frac{(1-f)(m_{\rm lo}^2-1)}{f(1-m_{\rm hi}^2)}.
$$

| High fraction | High multiplier | Neutral low multiplier | Break-even mean-squared score ratio |
|---:|---:|---:|---:|
| 0.25 | 0.7 | 1.126248 | 1.5790 |
| 0.25 | 0.6 | 1.185631 | 1.9018 |

The contest-cache spread is unmeasured. Ranking alone does not establish that KVzap scores are proportional to future attention. The formulas cover the changed body quantization term. Eviction, sink and tail distortion remain in the task loss, and coarse steps and dropped columns can change the rate slope.

## Five arms

| Arm | Base K / V | High multiplier | Low multiplier |
|---|---|---:|---:|
| k20v20 reference | 2.0 / 2.0 | 1 | 1 |
| k20v20 neutral | 2.0 / 2.0 | 0.7 | 1.126248 |
| k20v20 save 10% of body rate | 2.0 / 2.0 | 0.7 | probe-derived |
| k20v25 neutral | 2.0 / 2.5 | 0.6 | 1.185631 |
| k25v20 neutral | 2.5 / 2.0 | 0.6 | 1.185631 |

All tiered arms use $f=0.25$. For the saving arm, let $B$ be the reference body symbols' group-model bit cost divided by the number of kept body coefficients across K and V, including omitted coordinates in the denominator. The driver measures $B$ on the two plain probe items, then sets $m_{\rm lo}=2^{(0.10B-f\log_2 m_{\rm hi})/(1-f)}$. Thus the modeled saving is $0.10B$ bits per body coefficient before the tier bitmap and framing. The packed arm and its pack log contain the chosen multiplier.

Set `KVH_TIERS=f:m_hi:m_lo` to rank each layer and head's **already kept** body positions by descending score. Round $f$ times the count to the nearest integer, rounding halves up. Earlier positions win ties. Both kinds use the same flag. Recompute the fitted spread cutoff and the rANS group at that row's actual step. The forced tail uses its original step and sink rows use their original quantizer. The head basis makes a transform row local to one KV head.

The decoder has the keep mask and fixed basis. It never sees prefill scores. Two multipliers and a single bitmap in layer, head, then kept-position order let it reproduce all steps and groups. For $M$ kept body rows the payload is exactly $\lceil M/8\rceil$ bytes, with padding only in the last byte. At width 128 and the supplied 79.7× reference ratio, this predicts about 0.33% of a 4k archive or 0.37% at 16k, excluding framing.

The deterministic 4k CPU fixture (one layer, two heads, width 128, keep 0.20, neutral 0.7 split) had 1,381 body flags. They used **173 bytes of a 62,134-byte tiered archive (0.2784%)**. Removing just the tier field from that same archive saved 381 serialized bytes (0.6132%) including metadata and alignment. These figures measure side information on synthetic KV.

## Two-item coding probe

Run `bash kvhack/tools/loop_c11.sh` from the repo root with the cached assets and dev data used by c08. The driver uses the unpacked compressor with the plain pack's assets and the same pinned model revision as sbench. It selects one question-agnostic `niah_single_1` dev2 item at each of 4096 and 16384. The per-item torch dumps and the original KVH_LOG lines stay under `kvhack/out/c11_probe.*/`. The report goes to `out/ctx_entropy.txt`. To reread an existing probe, pass its two torch dump paths to `python kvhack/tools/ctx_entropy.py`.

Each dump records the int16 symbols and actual table IDs in coding order, with head, kept-order row and KLT column for each layer and kind. Rows start at zero after the sink. A missing neighbor contributes zero, including an omitted column, the first row of a head and column zero. Temporal context reads the immediately preceding kept row at the same column. Spatial context reads the immediately preceding physical column in the same row. Both use magnitude buckets 0, 1 and 2+. The packer removes the entire dump path.

The four empirical entropies condition on the current group, optionally adding the temporal bucket, spatial bucket or both. Count across layers and heads within one archive, as v10 does for its tables. Sum the bit costs across archives before dividing by symbol count. For each context the potential archive saving is $100\sum_{i,k}N_{ik}(H_{g,ik}-H_{\rm ctx,ik})/(8\sum_i A_i)$ percent, with $A_i$ the serialized archive size and $k$ the kind. In-sample entropy omits extra tables, finite frequencies, escapes and interleaving overhead. It estimates headroom before implementing a coder.

KVH_LOG measures rANS, mask, sink and mean/scale bytes. The same per-item line travels with the dump. Body and tail interleave in a single rANS stream. The report gives their exact combined share and estimates their separate shares by prorating those bytes by each class's group-model bit cost. Archive framing and other tensor payloads count in the denominator.

Compare the five arms on `r16 s16 r8 s8 lb r4 s4` with complete paired coverage. Check whether the neutral k20v20 split improves P at comparable serialized bytes and whether a coarser arm increases ratio while retaining reference P. For the coding hypothesis, compare the inferred whole-archive saving with the 37.2% gap. Two items can identify a context worth testing but cannot establish benchmark-wide savings or task quality.

All 165 contest CPU tests passed with `python -m pytest -p no:cacheprovider -q kvhack/tests`. A separate CPU driver check used synthetic inputs in place of the RULER harness and intercepted sbench. It produced both dumps and the entropy report, round-tripped all five packed arms, and checked the saving multiplier and shard list. Real RULER entropy, paired P and archive ratios await the GPU run.
