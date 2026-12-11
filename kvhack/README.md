# kvhack — Qwen3-8B KV cache contest (TA site)

Our own work for the real task. It is separate from the `./x` loop, which targets the practice task.

- `harness.py`: local stand-in for the judge (prefill → compress → torch.save → decompress → greedy decode).
  Question-agnostic mode is now the default (based on the team's calibration; `KVH_AGNOSTIC=0` is legacy diagnostics): only the context is compressed, and the question is fed afterwards.
- `solutions/`: solution versions, configured through `KVH_*` env vars; `v5.py` is the current one
  (question-agnostic reconstruction scoring + Lloyd-Max K3/V2 + zlib).
- `tools/bake.py src dst KVH_X=...`: freezes the env vars into a submittable `compress.py`.
- `tools/compare.py base.jsonl run.jsonl ...`: requires complete matching item sets and protocol by default; `--partial` explicitly labels diagnostics. Old logs lack identity metadata; regenerate the identity baseline and candidate before comparison.
- `out/sub*/compress.py`: files already submitted. `notes/submissions.md` lists their scores, and `notes/log.md`
  is the research log.

Run (GPU node): `python harness.py solutions/v5.py --per-task 2 --out results/x.jsonl`.

CPU-only contract tests from repo root: `python -m unittest discover -s kvhack/tests`.
Local quality estimates are not official leaderboard scores. Keep model/runtime versions fixed between baseline and candidate.
