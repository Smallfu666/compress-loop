# Bounded value repair

[Experiment #131](https://github.com/Smallfu666/compress-loop/issues/131). A real-key subset fixes the softmax support. Estimate the discarded contribution on the original prompt only. For each GQA group, compute target minus evicted output on 32 causal time steps. Let X be retained attention probabilities with protected sink and tail columns set to zero. Fit ΔV = Xᵀ(XXᵀ + λI)⁻¹E, where λ is 0.1 times the mean diagonal with a floor. Cap each adjustment to a quarter of its original row norm. The repaired values go through the same quantizer and entropy coder. No model or fitted parameters are required at decode.

## Source-only check

On NCHC5 527509 (44491b2), the first half of the last 64 prefill queries determined the fit. The other half measured transfer on five public documents. Pooled squared error fell 11.34% at .11 and 12.17% at .17. Every document improved in both arms. This proxy used unquantized rows. During actual encoding the most recent 32 queries are used for the fit.

## Actual public generation

914d4f6, NCHC5 H100 80 GB. The primary and confirmation panels use disjoint items from RULER, MRCR dev and LongBench dev. The original .20 control is identical across both jobs. MRCR and LongBench did not contribute any full-cache substring points here, so these data alone cannot establish reliable quality across tasks. The two auxiliary MRCR sums for repair .11 were 0.245 and 0.821 versus full 1.181 and 0.160. Peaks include the evaluation harness holding all arms.

| Job | Arm | Score | P | Ratio | Slowest | Losses / gains vs .20 |
|---|---|---:|---:|---:|---:|---:|
| 527515, 16 | Full | 11 | 100 | 1.00 | 10.39 s | |
| | .20 | 12 | 109.09 | 71.29 | 15.39 s | |
| | .11 plain | 10.75 | 97.73 | 121.50 | 15.35 s | 2 / 0 |
| | .11 repair | 11 | 100 | 121.22 | 15.32 s | 1 / 0 |
| | .17 plain | 11 | 100 | 82.77 | 15.33 s | 1 / 0 |
| | .17 repair | 12 | 109.09 | 82.61 | 16.62 s | 0 / 0 |
| 527531, 22 | Full | 18 | 100 | 1.00 | 13.27 s | |
| | .20 | 16.67 | 92.59 | 71.46 | 19.99 s | |
| | .11 repair | 17.17 | 95.37 | 121.76 | 24.14 s | 2 / 2 |
| | .17 repair | 18 | 100 | 82.89 | 20.09 s | 0 / 2 |

For 15 confirmation items actually between 4096 and 16384 tokens, the .11 arm reached 123.54× P100 and .17 reached 83.70× P109.09. Those subsets are diagnostics only. The official environment uses a different GPU. The repaired .17 arm was chosen for the second authorized entry because neither public panel contained a loss against the control.

Build in kvhack from the verified P08 no-reuse control with 'python notes/p30/build.py control repair17 .17'. The two independent NCHC5 builds produced identical SHA-256 digests, 75fa12cca055ec6b8fce66899d225d8134861e8fce116b19cc15cf76d2516d99 for the source and 190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8 for the shared fixed asset. Do not alter a submitted pack.
