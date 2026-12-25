# Cross-validation of frozen builds

The Bench and compression teams used these results to cross-check their evaluations. See [#224](https://github.com/Smallfu666/compress-loop/issues/224) for the main discussion and [#221](https://github.com/Smallfu666/compress-loop/issues/221) for the evaluation criteria. We did not submit this experiment.

## Findings for candidate selection

1. P82 reached 205.41× and P94.12 on 96 items, below the threshold of 95. The same build reached 207.31× and P97.05 on a separate set of 52 retrieval items. Retrieval alone cannot stand in for the full evaluation.
2. All three 300× builds scored 42/51 (P82.35) on the 96 items. At the same byte budget, P101 changed the generated text on 46 items, with 2 wins and 2 losses for no net gain. Improvements in synthetic training did not raise the total generation score on real examples.
3. The old frozen P1 build `c57bbc1b` lacked `self.ref`. Cluster job 528661 reproduced the failure at the first layer. The team’s fix `0f2d9f59` ran with the original fixed asset `f1ced1ca` on all 39 items, reaching 202.44× and P87.68. The set contained 13 items at each nominal length of 4K, 8K and 16K.

## Matched inputs across builds

We used Qwen3-8B BF16 in question-agnostic mode, compressing the context before supplying the question. Separate objects handled compression and decompression. P is 100 times the candidate’s total score divided by the full model’s total on the same inputs. The compression ratio is total raw bytes divided by total serialized bytes. All measurements use public samples.

| Build | Ratio on 96 items | Retrieval | Long documents | Dialogue | Total | P |
|---|---:|---:|---:|---:|---:|---:|
| P82 standard | 205.41× | 30/30 | 15/17 | 3/4 | 48/51 | 94.12 |
| P103 cross-rate correction | 205.41× | 30/30 | 15/17 | 1/4 | 46/51 | 90.20 |
| P82 high compression | 308.88× | 27/30 | 15/17 | 0/4 | 42/51 | 82.35 |
| P101 vector correction | 308.88× | 27/30 | 15/17 | 0/4 | 42/51 | 82.35 |
| P102 dual-readout correction | 303.64× | 27/30 | 15/17 | 0/4 | 42/51 | 82.35 |

The 96 items comprised 33 retrieval tasks, 39 long documents and 24 dialogues. Restricting actual prefix lengths to 4096–16384 left only 2 nominal 4K retrieval items.

An independent P82 check on 30 non-overlapping prefixes yielded 205.40× and 15/15. The full model scored zero on all six dialogues, so dialogue P was undefined. We excluded these 30 items from tuning and from the table.

## Bench team evaluation

| Set | Items | P82 score / full model | P82 ratio | P |
|---|---:|---:|---:|---:|
| 4K, actual length 2250–5203 | 26 | 24.80/25.90 | 210.77× | 95.75 |
| 16K, actual length 13439–22267 | 26 | 24.60/25.00 | 206.53× | 98.40 |
| Combined retrieval | 52 | 49.40/50.90 | 207.31× | 97.05 |

All 52 items came from RULER with seed `kvh`, skip 8 and 2 items per task. We kept items outside their nominal length range. Totals were 79,108,669,440 / 381,601,005 B. The slowest item took 6.97 seconds and peak memory was 23.95 GiB. Relative to the full model, 2 scores fell by at least 0.25 and 1 fell from at least 0.75 to at most 0.25. These counts use a different denominator from the Bench team’s `ref20` and cannot replace `pos_full`.

On the 26 items common to both runs, P82 scored 25/26 at 207.29× and the corrected P1 scored 22/26 at 270.75×. We matched fingerprints, lengths, full-model scores and raw byte counts item by item. P82 won 3 and tied 23. These items are a subset of the 52 above.

The planned 79-item set also included 27 long documents. The Bench team listed `triviaqa`, which is absent from all 39 documents in the local `bench2` validation set. That set cannot substitute for the Bench documents. If the sources differ, the hypothetical range in `pool.py` based on choosing any 27 documents does not apply either.

## Runtime checks and files

- [Private downloads and fingerprints](https://github.com/Smallfu666/compress-loop/issues/224#issuecomment-7674431535) are for team members only. Extract each tar archive into a separate directory to keep its fixed parameters together.
- [#227](https://github.com/Smallfu666/compress-loop/issues/227) tested each of three original file sets 16 times, covering repetitive, random and natural prefixes, irregular lengths and repeated switching. A fresh process loaded neither the model nor the tokenizer and decoded in reverse order. All 48/48 runs matched the expected BF16 dtype, shape and full K/V fingerprints, with finite values throughout. The slowest took at most 3.63 seconds, excluding answer generation.
- These checks cannot guarantee accuracy on unknown distributions or consistent results across hardware. [RULER](https://arxiv.org/abs/2404.06654), [HELMET](https://arxiv.org/abs/2410.02694) and [NoLiMa](https://arxiv.org/abs/2502.05167) support evaluating retrieval, long documents and multi-turn dialogue separately. None validates a conversion to official contest scores.

## Cross-checks between teams

[The sampling and scoring reply in #232](https://github.com/Smallfu666/compress-loop/issues/232#issuecomment-7675029008) covers the original 96 items. The 46 items in `tasks` comprised 33 retrieval items and 13 long documents, with full-model scores of 30 + 7. The 24 dialogues in `talk` came from MRCR validation and scored 4 for the full model. The 26 long documents in `reading` scored 10. We included every item in both totals, even when the full model scored zero. Retrieval counts were 2/18/13 for nominal lengths of 4/8/16K and 15/5/13 for actual prefix lengths of 4096–8191, 8192–12287 and 12288–16384.

Our primary metric, `harness.score`, awards credit for matching any reference answer on QA and LB. Other tasks score the fraction of reference answers matched. P82 scored 3/4 on MRCR. On the same outputs, `bench2.mrcr_score` checked the opening, stripped the required prefix and used `difflib` to score similarity, yielding 8.421242 / 7.889181. We kept that diagnostic separate from the primary score. Ivan reported a full-model similarity sum of 11.57. Until we isolate the discrepancy, each team should pair its results with its own full-model run.

The Bench team expanded its 79 items to 129 by adding 26 retrieval items at 8K and 24 MRCR dev dialogues. Dialogue alone cannot explain the entire difference between the panels. We recommend holding each output fixed and reporting the numerator and denominator for four sets — the original 79, those 79 plus 8K retrieval, those 79 plus dialogue, and all 129. `ref20`, `C7` and `identity` are distinct denominators. P82 has no official score.

### Historical official scores

[Item-by-item checks for cluster jobs 528725 and 528727](https://github.com/Smallfu666/compress-loop/issues/232#issuecomment-7675051137) used the same 96 inputs and fixed asset `190b6691`. Both builds scored 29/30 on retrieval, 19/17 on long documents and 3/4 on multi-turn dialogue. Each had 3 wins and 3 losses against the full model. Head to head, they had 0 wins, 0 losses and 96 ties, yet all 96 serialized lengths differed.

| Source | Score on 96 items | Local ratio | Historical official P |
|---|---:|---:|---:|
| [#758 handoff 2b3e83b3](https://github.com/Smallfu666/compress-loop/issues/231) | 51/51 | 72.4497× | 97.8248 |
| [#1335 P29 control ff5c012e](https://github.com/Smallfu666/compress-loop/issues/229) | 51/51 | 72.6816× | 90.4271 |

The two builds had identical primary scores on every item, so reweighting these items cannot distinguish them. This result neither explains the official gap nor establishes that the generated strings or decoded KV were identical. A single calibration point cannot establish whether a build will pass on unknown data. Keep separate records for reconstructed builds, original handoff files and Bench `ref20`.
