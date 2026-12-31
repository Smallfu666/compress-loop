# Results and evaluation

[Overview](README.md) · [C7 architecture](kvhack/notes/final-method.md) · [Evaluation setup](kvhack/README.md) · [Contest rules](kvhack/notes/official_rules.md)

## Official leaderboard

The team qualified with **#1434**. The contest ranked entries by packet compression ratio once performance reached 95. Times below are local to Taipei on 13 December 2026.

| Entry | Time | Packet ratio | P | Positions kept | Mean encoding time |
|---|---|---:|---:|---:|---:|
| **#1434** | 21:38:07 | **120.2740×** | **97.5163** | 100% | 1.042 s |
| #1490 | 23:36:46 | 286.8305× | 71.5848 | 100% | 1.887 s |
| #1491 | 23:36:52 | 286.8305× | 71.5848 | 100% | 1.945 s |

The [team handoff](https://github.com/Smallfu666/compress-loop/issues/16#issuecomment-7675273510) and [C7 record](out/p1_pca145_c7/README.md) identify #1434 as C7. The score service returned neither uploader identities nor file hashes. The final two entries each consumed a slot, six seconds apart. Their identical scores cannot establish who submitted them or whether the files matched.

The three shared candidates measured 205.4134×, 308.8794× and 308.8794× over 96 public items. The latter two stayed at or above 304.1468× across 16 prefix stress tests. [S4](kvhack/notes/r4s4-tier-fullrank-lowstep.md) measured 286.6× on only 13 public 16K examples. The similar ratio cannot identify either official entry.

## Public research results

We compared each codec against [identity](kvhack/solutions/identity.py) on the same 39 public RULER examples. There were 13 tasks at each nominal length, one example per task, with seed `kvh` and `skip=13`. Each run compressed only the prefix. The model saw the question after reconstruction. The public panel was reused throughout development and cannot establish performance on unseen inputs.

| Codec | Score / full cache | P | Serialized bytes | Packet ratio | Fixed bytes | Ratio with assets once |
|---|---:|---:|---:|---:|---:|---:|
| [p82tree](https://github.com/Smallfu666/compress-loop/issues/257#issuecomment-7872883435) | 35.8 / 36 | **99.44** | 180,410,372 | 307.31× | 86,716,109 | 207.55× |
| [aligned_pair](https://github.com/Smallfu666/compress-loop/issues/351#issuecomment-8024632287) | 33.7 / 36 | **93.61** | 83,026,332 | 667.77× | 103,114,362 | 297.85× |
| [depth_path](https://github.com/Smallfu666/compress-loop/issues/565#issuecomment-8251060232) | 33.8 / 36 | **93.89** | 87,723,890 | 632.01× | 103,114,362 | 290.52× |

Each panel contains 55,442,276,352 bytes of raw BF16 KV. Divide that total by the sum of `torch.save` packet sizes to obtain the packet ratio. The last column charges one copy of the fixed parameters across the whole panel. P is 100 times the sum of candidate scores divided by the sum of full-cache scores. All pairs count, including those where the reference scored zero.

### Final confirmation

The [frozen #565 revision](https://github.com/Smallfu666/compress-loop/tree/5d2f508a707660beaa0a107683917b1beaa98e76) passed the separate 13-pair development screen at 604.35× and P100. With 36 reference points in confirmation, P >95 required **more than 34.2 points**. The candidate earned 33.8. No complete run cleared both research thresholds.

| depth_path panel | Pairs | Score / full cache | P | Packet ratio |
|---|---:|---:|---:|---:|
| 4K | 13 | 11.9 / 12 | 99.17 | 604.34× |
| 8K | 13 | 11.0 / 13 | 84.62 | 618.13× |
| 16K | 13 | 10.9 / 11 | 99.09 | 645.76× |
| All nominal lengths | 39 | 33.8 / 36 | 93.89 | 632.01× |
| Actual prefix length 4,096–16,384 (subset) | 24 | 20.9 / 23 | 90.87 | 630.21× |

All five sampled caches matched in an independent decoder process. Across 39 packets, 5,588 exchanges changed 1,430,528 BF16 values. Two diagnostic errors fell on every pair, yet all 39 generation scores and packet sizes tied [#552](https://github.com/Smallfu666/compress-loop/issues/552). The diagnostics did not predict a gain in answer quality.

The final two development runs, [paired K/V exchanges](https://github.com/Smallfu666/compress-loop/issues/568#issuecomment-8252041016) and [causal query replay](https://github.com/Smallfu666/compress-loop/issues/570#issuecomment-8253051985), scored P92.31 at 604.36× and 604.35× respectively. Both stopped after 13 pairs. [#546](https://github.com/Smallfu666/compress-loop/issues/546) covered only 4K and 8K. [#572](https://github.com/Smallfu666/compress-loop/issues/572) stopped before GPU evaluation. None has a 39-pair result.

### Where the high-ratio codec lost quality

| aligned_pair panel | Pairs | Score / full cache | P | Packet ratio |
|---|---:|---:|---:|---:|
| 4K | 13 | 11.8 / 12 | 98.33 | 645.21× |
| 8K | 13 | 10.9 / 13 | 83.85 | 666.68× |
| 16K | 13 | 11.0 / 11 | 100.00 | 673.65× |
| All nominal lengths | 39 | 33.7 / 36 | 93.61 | 667.77× |
| Actual prefix length 4,096–16,384 | 24 | 20.7 / 23 | 90.00 | 668.93× |

The last row is a subset. On those same 24 pairs, `p82tree` reached P99.13 at 306.49×. The only gain from aligning differences over [the previous codec](https://github.com/Smallfu666/compress-loop/issues/320) occurred at 19,757 positions, outside this range. Five sampled confirmation packets reproduced the exact BF16 cache hashes in a separate decoder process without the model. This check covered the first accepted and fallback calibration case per length where present.

The research goal requires **both >600× and P >95** on the complete 39 pairs. The 13-pair 4K development screen uses `skip=8`. Its P100 at 650.20× for `aligned_pair` did not carry over. Conversely, `p82tree` scored P92.31 at 320.16× on that screen. Neither screen substitutes for confirmation.

<details>
<summary>What we learned from predicting layers and repairing residuals</summary>

| Experiment | Public evaluation | Packet ratio | P |
|---|---|---:|---:|
| [Two-layer prediction with SVD residuals](kvhack/notes/palu_ar2/README.md) | 26 pairs, 4K | 492.92× | 22.84 |
| [Shared KV anchors](kvhack/notes/context_ar2/README.md) | 39 pairs, 4K–16K | 530.32× | 35.23 |
| [Closed-loop prediction](kvhack/notes/closed_loop/README.md) | 39 pairs, 4K–16K | 461.59× | 5.83 |
| [Two earlier value layers predict key residuals](https://github.com/Smallfu666/compress-loop/issues/399#issuecomment-8072016471) | 13 development pairs, 4K | 646.96× | 90.38 |

At the same 492.92× rate, direct SVD, one-layer and two-layer predictors scored P18.79, P20.91 and P22.84. Later experiments kept the entire `aligned_pair` packet and sent optional corrections. In #399, the corrections recovered 52 additional distant attention winners on diagnostic probes. Both examples that lost points gained three such hits each. A better top position was a poor predictor of the generated answer.

</details>

## Cross-team checks

<details>
<summary>How changing only the conversation scorer affected 96 paired examples</summary>

Job 528734 reused the same outputs from four frozen codecs and the full model. The primary score uses the harness substring check. The alternate score changes only MRCR, checking and removing the required prefix before comparing text with `difflib`.

| Frozen codec | Ratio | Primary score | Primary P | Alternate score | Alternate P |
|---|---:|---:|---:|---:|---:|
| P82 standard | 205.4134× | 48/51 | 94.1176 | 53.4212/54.8892 | 97.3256 |
| P82 high ratio | 308.8794× | 42/51 | 82.3529 | 47.0185/54.8892 | 85.6608 |
| P101 | 308.8794× | 42/51 | 82.3529 | 46.5477/54.8892 | 84.8031 |
| P102 | 303.6441× | 42/51 | 82.3529 | 47.2329/54.8892 | 86.0513 |

P82 standard's MRCR score changed from 3/4 to 8.4212/7.8892. It crossed 95 only under the alternate scorer. Its primary P remains 94.1176. Another team's reference similarity sum of 11.57 remains unexplained. Historical entries #758 and #1335 tied on every local item, yet only one cleared the official threshold.

</details>

<details>
<summary>RULER retrieval panels and the incomplete 79-item comparison</summary>

Each panel used seed `kvh`, skip 8 and two examples per task, with no actual-length filter. Each denominator comes from the full model on those same examples.

| Nominal length | Pairs | P82 / full cache | Packet ratio | P |
|---|---:|---:|---:|---:|
| 4K | 26 | 24.8000/25.9000 | 210.77× | 95.75 |
| 8K, separate follow-up | 26 | 24.2333/24.5667 | 205.45× | 98.64 |
| 16K | 26 | 24.6000/25.0000 | 206.53× | 98.40 |

The 4K and 16K panels account for 52 of the planned 79 items, totaling 49.4/50.9, 207.3073× and P97.0530. The separate 8K run (job 528732) covered 6,011–11,072 positions. The other 27 long texts remain unidentified. We also lack ordered fingerprints for the MRCR split of the other team's 129-item evaluation. See the [split correction](https://github.com/Smallfu666/compress-loop/issues/232#issuecomment-7675169096). These panels cannot be pooled into an official estimate.

</details>

[96-item report](kvhack/notes/p108/README.md) · [Compression handoff](https://github.com/Smallfu666/compress-loop/issues/224) · [Evaluation review](https://github.com/Smallfu666/compress-loop/issues/232)
