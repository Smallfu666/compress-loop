# sc3 — the oracle bound at keep .03: the ceiling is the budget, not the ranking

ds-SC3, 2026-12-13. Branch `research/ds-latent`. **0 GPU, 0 SU.** Deliverable `reports/sc3_oracle03.json`,
analysis `notes/sc3_oracle.py`. Time box 45 min.

## The question

keep .18 is 87.89× / P 89.46 and keep .03 is 393.63× / P 30.03. The board's first place is 343.80× / P 95.93 — the
same byte budget as our keep .03, 66 points higher. If a perfect selector at keep .03 only reached ~40, then 3 % keep
is information-starved and the board entry must be doing something else entirely. This note bounds that ceiling
without a GPU.

## What was measured (r18, `research-ds-lead/.runs/gpu-1027045`, job 1027045, sha 6187bb0)

26 RULER 16k items, one prefill shared by both arms, v10 `unit=head fit=all`, KVzap selection, step 2.0/1.9,
`KVH_TAILSTEP=0.5`, rANS. Per-item rows: `r16_k03.jsonl`, `r16_k18.jsonl`, `base_r16.jsonl`.

At keep .03, **16 of 26 items score exactly 0** and 7 of the 18 retrieval items are above zero — the arm is bimodal,
not uniformly degraded. `B/row` is 43.4 at keep .03 against 32.4 at keep .18: the *same* codec spends 34 % more per
kept row when it keeps fewer rows. That is the thread the whole note pulls.

## Where the bytes go (fitted on the 52 item×keep points, CPU only)

`nbytes = (kept_rows − 288·ntail)·x + 288·ntail·y + sink`, with the sink at v8's 4-bit rate.

| | B/row |
|---|---|
| freely selectable body row | **30.25** |
| forced tail row (last 128 tokens of the context) | **76.50** (2.53×) |

The tail term is not a free parameter: `n` varies 12.6k–22.4k while the forced tail stays at 128 rows, so the two
costs separate. Dropping the tail term raises the median residual from **0.8 % to 18 %** of `nbytes`.

At keep .03 that means:

| | keep .18 | keep .03 |
|---|---|---|
| body rows per head | 2918 | **383** |
| body coverage of the context | 17.3 % | **2.25 %** |
| tail share of kept rows | 4.3 % | 25.5 % |
| **tail share of bytes** | 10.1 % | **45.1 %** |
| bits per kept value | 1.01 | 1.35 |

**45 % of our bytes at the leaderboard's operating point buy 0.8 % of the tokens, at a 2× finer step, before the
selector is consulted.** The selector's real budget is 2.25 % of the context, not 3 %.

## Are the answers in that tail? No

The answer literal of each item was located in its RULER context and tokenised (`notes/sc3_oracle.py`, part B):

- **0 of 18** retrieval answers (niah ×16, vt ×2) sit inside the last 128 context tokens.
- depth is spread over 0.002–0.975 and does **not** predict keep .03 success (depth 0.765 passes, depth 0.011 fails).

So the 45 % is not protecting answers. It is spent on haystack text.

## The bound

`P = 100·Σscore/Σbase` on the same 26 items. Set only the 18 retrieval items to their uncompressed score and hold
cwe/fwe/qa at their measured keep .03 values:

| construction | P |
|---|---|
| measured, keep .03 | 30.03 |
| measured, keep .18 | 89.46 |
| **oracle lo** — retrieval perfect, counting unchanged | **81.7** |
| **oracle hi** — also counting/qa at their keep .18 level | 94.6 |

`lo` needs no coding gain: an oracle keeps a ≤10-token needle in all 36×8 slots for 2880 of 110 304 body rows
(2.6 %), and keep .18 already proves the same body rows at 1.01 bits/value carry it (14 of 16 niah items at 1.0).
`hi` is optimistic because nothing argues the counting tasks reach their keep .18 score at 2.25 % coverage.

**The ceiling at keep .03 is ~82–95, not ~40.** 3 % keep is not information-starved; the board's 95.93 at 429 B/token
sits inside this band and is consistent with our *codec* being fine and our *budget split* being wrong.

## What that makes worth doing, and in what order

At identical bytes per head (21 378 B), moving bytes out of the forced tail:

| arm | body rows/head | coverage | gain |
|---|---|---|---|
| as deployed (128 rows @ step ×0.5) | 383 | 2.39 % | — |
| tailstep 1.0 (env only) | 579 | 3.62 % | **+51 %** |
| tail 16 @ step ×0.5 | 666 | 4.16 % | +74 % |
| tail 16 @ step 1.0 | 691 | 4.32 % | +80 % |

Both are a one-line change, and both are free in bytes. That is cheaper than a new scorer, and it has to happen
*before* any scorer comparison means anything.

The nearest measured point to that control is not mine: `notes/ctrl.md` (job 1027135, pending when this was written)
runs `rand25`, a random selector at keep .25 against KVzap at .25. It is at the wrong keep to settle .03, but it is
the same question one octave up, and it is the one to read before trusting any selector verdict on this slice.

Prediction on the brief's key control (written before the run): **uniform stride will not beat KVzap on niah**. The
keep budget is global over (layer, head, token), so a token that scores high survives in many heads at once, which is
what a needle needs; a stride keeps each token in ~2.4 % of the 288 (layer, head) slots. If the arm comes back with
uniform ≥ KVzap, that prediction is wrong and KVzap is actively harmful at low keep.

## GPU request (4 SU, not run)

18 retrieval items, same item hashes, `--skip 2 --per-task 2 --lengths 16384`:

1. `tail128_step1.0` — `KVH_TAILSTEP=1.0`, env only. Predicts P > 30.03.
2. `stride_top3` — every 33rd body row instead of the KVzap top 3 % (`KVH_SEL=stride` in `solutions/v10.py`).
   Predicts worse on niah, about equal on cwe/fwe.
3. `tail16_step0.5` — needs `KVH_TAIL` in `solutions/v10.py`. Predicts the largest gain if the tail is pure waste.

r18 priced 26 items per arm at ~5 min of GPU, so 18 items is ~3.5 min ≈ 3.6 SU per arm: two arms fit 4 SU only if the
cap is soft, one arm fits hard. **The oracle arm itself is not requested** — it needs the answer positions inside
`compress()`, i.e. a harness hook and a reviewed PR to shared tooling. The 81.7 above stands without it.

## Overlap

#137 (geometric coverage at a 5.5 % row budget) and #140 (stratified sample with inverse-probability multiplicities)
are building coverage *selectors* and score teacher-attention SSE at .055/.11. This note builds no selector, scores
no attention and measures P at .03; it prices the budget the selector runs in. Not a duplicate, and nothing here
competes with their drop conditions. `notes/ctrl.md` (ds-CTRL, `rand25` at keep .25) is the closest neighbour: same
slice, different keep, a selector control rather than a budget decomposition.

## Caveats

- 81.7 / 94.6 are bounds of a construction from the keep .18 scores, not measurements of an oracle run.
- 26 items, ~4 P per item, one item set, one model revision. Cross-job values are not comparable.
- the byte model is a mean-cost model (0.8 % median residual); 45 % is a mean, not a per-item guarantee.
- the tail is the last 128 tokens of the *context*; in agnostic mode the question and answer prefix are fed after the
  cache, so the tail protects neither.
- `in_tail=0` is asserted for the 18 retrieval items only; cwe/fwe/qa answers are counts or derived spans.
