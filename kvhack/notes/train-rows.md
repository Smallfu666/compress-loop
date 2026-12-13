# C arm: the kept KV rows as trainable parameters

**Question.** If the rows that survive selection are not the original rows but *free parameters* trained to absorb
the dropped rows' function, how much of the lost cache comes back? No dropped row returns and no extra bit is
spent, so any gain belongs to the retained representation itself.

**External basis.** Cartridges (2025) trains a KV prefix by self-study and holds ICL quality at ~38.6x in fp16;
Kuratov et al. (2025) show a per-sample optimised vector reconstructs thousands of tokens losslessly. Both say the
retained KV is a parameter, not an artefact of selection.

**Preregistered verdict (written before the run).**

| equivalent keep | verdict |
|---|---|
| >= 0.06 | PROMISING: the mechanism exists, engineering the B/D arms is worth it |
| 0.04 - 0.06 | EDGE |
| < 0.04 | DEAD: 1000 steps does not buy a third of the rows |
| train-probe KL falls, held-out KL does not | DEAD: overfits the restatement, does not generalise |

**Setup.** One item, RULER s16 `niah_single_1` skip 2, context only (no question). Qwen3-8B @ b968826d, bf16.
Selector and decoder unchanged: KVzap-Linear global top-K, `v16._select` unit=head, sink 4 verbatim, tail 128
forced. Teacher = the full 16k cache. Student = the same cache with only the kept rows present, per-head mask over
the compact rows, exactly the shape the judge's decode path sees. Loss = mean KL(teacher||student) over probe
positions; AdamW lr 2e-3, cosine, grad clip 1.0, 1000 steps on the kept K and V rows only.

**Probes are different types on purpose.** Training probe: an instruction plus a *verbatim span of the cache's own
token ids* from the middle of the context (a copy task, the KVzip restatement idea). Held-out probe: text the model
generates after the context itself — a two-sentence continuation and a self-written Q&A — teacher-forced, unrelated
to the RULER question.

**Scale.** Frozen-value ruler: the same held-out probe at keep 0.03/0.05/0.08/0.12 with the original row values.
The trained arm's held-out KL is inverted through that curve (log-linear in keep) to an equivalent keep. Both KL and
top-1 agreement are reported at every point, plus `rel|dK|`, `rel|dV|`, actual steps and steps/s.

**Cost.** One H200, `--time 00:11:00`, 12 SU ceiling. Code: `kvhack/tools/train_rows.py`; output
`reports/train_rows.json`.
