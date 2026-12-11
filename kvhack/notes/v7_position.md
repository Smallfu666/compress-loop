# v7: v5 with full-length output

`decompress` returns every layer at the original length n, with mask False on the empty slots. v5 returned the kept
length, so a judge that numbers the question from the cache length places it too early.

Evidence so far, on our harness with H200 (39 dev items, `--skip 0 --per-task 1`):

| candidate | board P | normal | positions from cache length | mask ignored | mask tiled |
|---|---|---|---|---|---|
| submission 112 | 24.97 | 48.8 | 11.2 | 48.8 | 41.3 |
| submission 123 | 17.93 | 73.5 | 4.1 | 72.9 | 68.2 (26 items) |

Moving the keys by L - n instead restores the score on 39 of 39 items (34.3, 1.9 without it; head scope, keep 0.25,
pool 31). 
**This does not explain the board.** The contest docs say decoding continues from the original positions, which is what
our harness already does, and the simulated scores miss the board's by a wide margin. The gap is unexplained. Full-length
output stays because the mask costs no bytes.

The board also shows P values of 99.9934 and 100.0037. Substring scoring on 30 RULER items cannot move in steps smaller
than 0.056 %, so the judge's items or scorer are not the ones in our harness. Treat every local P as a relative number.

v5 frontier, layer scope, K3/V2 (P / ratio / items):

| keep | pool 1 | pool 31 |
|---|---|---|
| 0.25 | 98.7 / 25.5 / 71 | 87.8 / 25.5 / 71 |
| 0.18 | 91.4 / 35.4 / 76 | 74.0 / 35.3 / 78 |
| 0.125 | 79.8 / 50.8 / 78 | 57.3 / 50.8 / 78 |
| 0.09 | 50.3 / 70.3 / 78 | 35.5 / 70.1 / 62 |

The job hit its time limit and one arm ran out of memory, so some arms miss items.

v7 at keep 0.25, pool 1, K3/V2, ratio 25.5 (job 1008218, H200):

| items | condition | P |
|---|---|---|
| dev, per-task 1 (39) | positions from cache length | 99.0 |
| dev, per-task 1 (39) | mask ignored | 99.2 |
| dev2, `--skip 2`, per-task 2 (78) | normal | 95.3 |
