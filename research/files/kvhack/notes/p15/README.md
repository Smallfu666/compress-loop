# P15 · Exclude source matches in replay selection

Issue #108. Use the same next-token diagnostic as P14 with fresh synthetic seeds 41, 42, 43. The compressor has only the prefix. Replay eight 16-token slices, each after the entire prefix with a causal continuation. Keep 10% of the positions in each head, always including four sinks and the last 64 rows. All arms have the same number of ordinary rows and no summaries.

- T ranks by attention mass from the last 64 prefix queries.
- R ranks by attention mass from the proxy replays.
- F ranks by the summed squared change to attention output when deleting one row. Given attention p on the row, its value v and output y, the exact change is p (y − v) / (1 − p). Clamp the denominator at 1e-6 for numerical safety.
- X uses F, but excludes any segment that copied the position being scored. Average over the remaining segments to avoid penalizing those positions.

Measure full-model KL, top-1 agreement and target NLL on independent lookups 4, 9, 14, 19, 24 and 29. X must improve KL on every document over T, improve pooled KL over T by at least 10%, beat both F and R on pooled KL, and not increase pooled NLL over T. Keep each comparison regardless of outcome. Counted rows do not establish serialized size. No quantization, competition questions or official scores are involved.

    OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m pytest -q kvhack/notes/p15
    OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -u kvhack/notes/p15/crossfit.py

## Result at d6ac415

All three unit tests and three synthetic documents finished. The 18 held lines contained 381 scored positions. See [issue #108](https://github.com/Smallfu666/compress-loop/issues/108).

| Selector | Pooled KL | Top-1 agreement | NLL |
|---|---:|---:|---:|
| T | 1.14798 | 59.32% | 3.39931 |
| R | 0.73953 | 65.62% | 3.03543 |
| F | 0.71579 | 66.14% | 3.00926 |
| X | 0.73357 | 63.78% | 3.02613 |

X improved on the trailing-window baseline but lost to F on all three documents. The proposed exclusion failed. F was a control selected after the comparison. Its KL was 37.65% below T and 3.21% below R. Check it on fresh data and under quantization before attributing value to the sensitivity score.
