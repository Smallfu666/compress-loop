# E1: one fixed global basis, really stored, every token kept

**Question.** `X ~= Z B^T` with **B fixed and shipped in assets** (assets are not counted in the ratio) and no
token dropped. This is the arm #40 never ran: #40 fitted a basis per item (`KVH_OWN=1`, rank 1400), which is the
best any rank-r truncation can do, and got RULER 92.8 / MRCR 63.5 / LB 62.9 at 6x. A fixed basis can only be
worse in reconstruction error — the open question is whether P follows.

| arm | basis | assets | Z | expected ratio |
|---|---|---|---|---|
| A | rank 1400, int8, one step per direction | 98.4 MiB | 2 bit, per-column scale | ~330-420x |
| B | rank 2250, 4-bit packed, one scale per direction | 79.1 MiB | 2 bit, per-column scale | ~230-280x |

**Decision line, fixed before the run (this file is committed before the job).** Board = 0.66 x RULER(r16, 26
items, `--skip 2 --per-task 2`) + 0.20 x LB(dev, 39 items) + 0.14 x MRCR(**#40's 63.5 substituted**, not re-run).
`< 85` dead; `85-92` edge, report and stop; `> 92` alive, worth a dictionary and a real entropy coder.

**Data split.** The basis is fitted on public text only (WikiText-103 train, fineweb-edu CC-2013-20,
ultrachat-200k at pinned revisions) — never on RULER, LongBench or MRCR. Every 10th segment is held out whole,
but that holdout is the same corpora, so it is a sanity number, not a quality claim (this is the trap #40's
`fit_basis.py` fell into). The evaluation items are the *committed* identity baselines
`tools/e1_baselines/ruler_r16_skip2.jsonl` (26 items, Qwen3-8B b968826d, protocol `agnostic:mask=normal`) and
`tools/e1_baselines/lb_dev.jsonl` (39 items), matched item-for-item by `item_hash` before any model is loaded.
P = 100 x sum(score) / sum(baseline score) over those exact items, the same denominator #40 used.

**Codec** (`solutions/e1.py`). lr0's coordinates: K de-RoPE'd, per-head mean removed, one scalar RMS per
(layer, kind), heads and kinds joined into one 73728-wide row. Every token is coded; the four sink tokens are
stored verbatim as in lr0/v10, because they are outliers that would inflate a per-column scale.
`assets.pt` holds the basis as the bytes that are actually used: int8 with one step per direction (arm A), or
4-bit packed two codes per byte with one RMS scale per direction and one Lloyd-Max table fitted on the pooled
entries (arm B). `unpack_basis()` is the only way a basis is produced, and it is not re-orthonormalised —
unlike lr0's `KVH_BQ`, which rounded a copy and then used a QR of it, so no measured lr0 number ever had a
rounded basis in the decoder. Z is coded at 2 bits with one scale per latent column and the fixed
unit-Gaussian Lloyd-Max points (MSE 0.1175 sigma^2), packed four codes per byte.

**CPU round trip before spending GPU** (`$HOME/tmp/ds-e1/e1_smoke.py`, captured `generic4k.pt`, rank 64,
one basis fitted on 1024 body tokens, holdout the rest): measured relative residual 0.55234 (int8) and 0.56769
(4-bit) against the arithmetic prediction `truncation + 0.1175 x kept` = 0.55101 / 0.56711, i.e.
measured/predicted 1.002 and 1.001. Sinks bit-exact, all finite, pack/unpack exact at rank 1400 and 2250.
So the error of the shipped codec is exactly "rank truncation with the stored basis + 2-bit latent noise".

**Verdict: DEAD, both arms, and not near the line.** The job finished in 265 s on 2 H200 = **8.83 SU**
(not 20) before the stop order arrived.

| arm | assets | rank/bits | ratio (RULER) | RULER P | LB P | board | residual |
|---|---|---|---|---|---|---|---|
| A | 98.44 MiB | 1400 / int8 | 374x | 32.37 | 36.36 | **37.53** | 0.1948 |
| B | 79.11 MiB | 2250 / 4-bit | 243x | 1.38 | 27.27 | **15.25** | 0.2456 |

The residual chain on the captured KV (real pack -> unpack -> reconstruct, basis never re-orthonormalised):
own basis per item r1400 **0.0566** (E0/#40) -> fixed basis r1400 exact **0.1948** -> fixed r1400 4-bit
**0.2456** -> + 2-bit Z **0.2889**. So the fixed basis costs x3.4 against the optimum, basis quantisation
costs +0.051 at 4 bits and +0.28 at 2 bits (per-direction scale + Lloyd-Max table, not a uniform grid), and
the 100 MiB cap allows rank 733 in the int8 form. The fit's own held-out numbers say why: rank 1400 keeps
K 0.8584 but V only 0.7043 — one 73728-wide basis spends ~19 directions on each of the 72 (layer, kind)
blocks and V needs far more than that.

MSE does not order P smoothly: arm B is 0.025 worse in residual and 30x worse on RULER (1.38), with fluent
but needle-free predictions. Any future latent arm has to be priced by P.

Details: `reports/latent_e1.json` in the search tree; per-item rows and energy logs in
`.runs/gpu-1022862/`.
