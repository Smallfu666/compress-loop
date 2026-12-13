# Panels and item data (Ivan, 1 x RTX 4090)

Every file is bench2 JSONL (`id, task, context, question, answer_prefix, answer, max_new_tokens`).
Run any of them with `python kvhack/tools/bench2.py --solution <sol> --data kvhack/panels/<file>.jsonl`.
Item ids are `<set>|<item id>`; `*.ids` lists them one per line.

| file | items | contents | sha256 (first 12 hex) |
|---|---|---|---|
| `panel213.jsonl` | 213 | all labelled items of #87 / #134: r2 52 + r3 52 RULER, mrdev 16 + mrval 16 + mrtest 26 MRCR, b2dev 26 + b2val 25 LongBench | d3002382e936 |
| `panel50.jsonl` | 50 | fixed panel: RULER 24, MRCR 13, LongBench 13, about 2/3 long; built by `tools/panels/mkpanel.py` | 717cc7ecc52c |
| `screen144.jsonl` | 37 | #144 / #145 screen: 7 keep .16 losses vs keep .20 plus 30 controls (`tools/panels/mkscreen.py`) | 0813e4063fb0 |
| `panel30b.jsonl` | 30 | #154 disjoint panel (19 from panel213, 11 from b2test) | 6636ea29d578 |
| `b2{dev,val,test}-le12k.jsonl` | 26 / 25 / 48 | LongBench (qasper, 2wikimqa, hotpotqa, multifieldqa, musique, narrativeqa, passage_retrieval), ≤ 12k tokens | 0d3975be11e0 / 49d85e9a0721 / 42b3ae6b80b3 |
| `mr{dev,val,test}-le12k.jsonl` | 16 / 16 / 26 | MRCR 2 / 4 / 8 needle (multi-turn dialogue), ≤ 12k tokens | 175b9a9d686a / d29044f0d699 / d0f49e9cf9ec |

RULER items in r2 / r3 come from `harness.load_items([4096, 8192], 2, "kvh", skip)` with skip 2 / 4 on the
`simonjegou/ruler` snapshot `24adceac`; `tools/panels/mkpanel213.py` rebuilds `panel213.jsonl`.

**Scoring:** use `tools/panels/an50b.py`'s rules.
- RULER and LongBench: substring, and token F1 for LongBench.
- MRCR: the official grade. The prediction must start with the 10-character prefix; the score is then difflib on the body.
- The older `an50.py` scored MRCR by substring, so the whole answer had to appear verbatim. That underestimated every lossy arm (see #169).
- The analysis scripts read results from the 4090 run folders, so their paths are local. The scoring functions `sub`, `f1` and `mrcr` are self-contained.

Keep .20 references (k20_q4, identity) for all 213 items are on the 4090. Ask Ivan if you need them pushed.
