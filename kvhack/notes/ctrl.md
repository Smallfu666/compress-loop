# CTRL — does our ruler see a method that is already known to work?

ds-CTRL, 2026-12-13. Branch `research/ds-latent`. Cap **10 SU**, time box 60 min. Driver
`kvhack/tools/ctrl_run.py`. Deliverable `reports/ctrl_positive.json`. **This note is committed before the job.**

## Why a control and not another try

Tonight produced 23 verdicts and every one was negative. A measuring instrument that has never been shown to
register a success cannot be trusted to report a failure: if the slice, the metric or the decode path cannot
recover a method that is already known to score ~100, then the 23 verdicts say something about the instrument, not
about the ideas. This try only asks whether the instrument moves.

## The known-good method

`notes/public_contest_recon.md` @ `51d4f62`, participant-reported, not our own measurement:

| method | keep | official P | their local |
|---|---:|---:|---:|
| KVzap-Linear + INT4 | 25 % | **99.85** | 99.86 (100 RULER questions) |
| KVzip+ + INT4 | 50 % | 100 | 100.43 |
| SnapKV-like + INT4 | 50 % | 29.89 | not run |
| sgoina 3-bit/2-bit, full length | 100 % | 99.44 | 100 (9 sequences) |

We hold the KVzap-Linear weights (`assets_kvzap.pt`, nvidia/KVzap-linear-Qwen3-8B @ bfb0a917) and v10 already
selects with them, so the positive control is a re-run of our own deployed selector at the public operating point.

## Arms (registered, in order)

| arm | selector | keep | step K/V | predicted |
|---|---|---:|---|---|
| `kvzap25` | KVzap-Linear (deployed) | 0.25 | 0.5 / 0.7 | P ≈ 100 |
| `rand25` | uniform noise, same code, same budget | 0.25 | 0.5 / 0.7 | P ≪ 95 |
| `identity` | none (the committed baseline rows) | — | — | P = 100 by construction, 0 SU |

`rand25` is the negative control the brief asks for: SnapKV's tail-window selection is not implemented in v10, and
a random keep of the same size is the stricter negative (it keeps no structure at all). It is implemented by
replacing `_scores` with `torch.rand` seeded per item, so the *same* `_select` budget arithmetic runs: identical
keep count, identical forced 4 sinks and 128-token tail, identical codec, identical assets. One shared prefill per
item feeds both arms; the only difference between the arms is which slots survive.

Steps 0.5 / 0.7 are chosen deliberately: the control must give the known-good method its best shot, so the coder
is the near-lossless end of our own curve (v10 handover: keep 0.20 at 0.5/0.7 gave **P 100 on 11 RULER 4k items**).
INT4 is ~4 bits per value; this codec is coarser in bits but the per-head KLT makes it near-lossless in P. A low
score here therefore indicts the instrument, not the codec.

## Metric, item set, and the resolution

P = `100 · Σscore / Σbaseline score` on the same items, `score` = `harness.score` (substring), baseline = the
committed identity rows `tools/e1_baselines/ruler_r16_skip2.jsonl` (26 RULER s16 items, `--skip 2 --per-task 2`,
13 tasks × 2, model pinned `b968826d`, protocol `agnostic:mask=normal`), matched by `item_hash`. Ratio =
`Σorig / Σnbytes`, `nbytes = torch.save(obj)`.

Baseline score sum is **24.20**, so **one item is 4.13 points of P**: `P ≥ 95` allows losing about one item,
`P < 90` means about 2.5 items or more. This is the same slice and the same coarseness every other ds try used; it
is not made finer here, because the point is to test the instrument as it has been used.

## Decision rule, fixed

- `kvzap25 P ≥ 95` → the ruler detects a known-good method; the 23 negative verdicts stand.
- `90 ≤ kvzap25 P < 95` → edge: record the local-vs-official offset, claim no verdict on the ruler.
- `kvzap25 P < 90` → the ruler is broken; every verdict it produced has to be re-examined.
- `rand25 P ≥ 95` → the slice cannot separate a good selector from a random one; the pass above is void.

## Budget

One `./x gpu --gpus 1 --time 00:11:00` job. The loop self-limits at `--budget-s 420` and sizes the item count from
the first item's measured cost, so the actual spend stays under 10 SU even if the codec is slower than the
identity-priced estimate; if it stops early every arm keeps the same item prefix. Nothing else runs.
