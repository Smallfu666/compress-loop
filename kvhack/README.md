# kvhack — Qwen3-8B KV cache contest (TA site)

Development ended on 20 December 2026. The [official leaderboard entry](../RESULTS.md) was #1434 at 120.2740× and P97.5163. The root `./x` loop belongs to the earlier practice task.

[Post-contest context residuals](notes/latent_residual/README.md) reached 307.31× at P99.44 on 39 previously used public RULER pairs and 306.49× at P99.13 on the 24 in-range pairs. The separate 13-pair development set scored P92.31. Including the fixed asset once reduces the 39-pair ratio to 207.55×. The team did not submit this experiment. Reproduction needs the external P82 309× files described in the linked notes.

- `harness.py`: local stand-in for the judge (prefill → compress → torch.save → decompress → greedy decode).
  Question-agnostic mode is now the default (based on the team's calibration; `KVH_AGNOSTIC=0` is legacy diagnostics): only the context is compressed, and the question is fed afterwards.
- `solutions/`: [final leaderboard method](notes/final-method.md) (`v17_pca_allpos.py`), [post-contest SVD experiment](notes/palu_ar2/README.md), [shared KV and two-layer prediction](notes/context_ar2/README.md), [closed-loop KV prediction](notes/closed_loop/README.md) and earlier codecs. The v5 example below is a historical baseline.
- `tools/bake.py src dst KVH_X=...`: freezes the env vars into a submittable `compress.py`.
- `tools/compare.py base.jsonl run.jsonl ...`: requires complete matching item sets and protocol by default; `--partial` explicitly labels diagnostics. Old logs lack identity metadata; regenerate the identity baseline and candidate before comparison.
- `out/sub*/compress.py`: files already submitted. `notes/submissions.md` lists their scores, and `notes/log.md`
  is the research log.

Run (GPU node): `python harness.py solutions/v5.py --per-task 2 --out results/x.jsonl`.

CPU-only contract tests from repo root: `python -m unittest discover -s kvhack/tests`.
Local quality estimates are not official leaderboard scores. Keep model/runtime versions fixed between baseline and candidate.

## Reproduce on your own GPU

Use a CUDA-enabled PyTorch environment, **not** the root CPU lockfile. The harness imports `torch`, `transformers`,
`pyarrow` and uses Hugging Face model downloads. Start with the original author's working GPU environment versions
(`python -m pip freeze`); exact package versions have not been checked into this repo yet. Do not blindly upgrade
Transformers: the harness depends on its attention/cache APIs.

```bash
cd kvhack
# Use your existing compatible GPU environment, or create one after agreeing on its package versions.
export KVH_PYTHON=/path/to/your/gpu-venv/bin/python
"$KVH_PYTHON" -c 'import torch, transformers, pyarrow; print(torch.__version__, transformers.__version__, pyarrow.__version__); assert torch.cuda.is_available()'
export KVH_DATA=/path/to/ruler-data
export HF_HOME=/path/to/your/huggingface-cache
mkdir -p results logs
```

The research log names `simonjegou/ruler` as the public dev source. Agree on a dataset commit and file SHA256s with
the original author; the repo does not contain the data or a verified download manifest yet. Expected layout:

```text
$KVH_DATA/
  4096/test-00000-of-00001.parquet
  8192/test-00000-of-00001.parquet
  16384/test-00000-of-00001.parquet
  lb/items.jsonl                     # optional public LongBench subset
```

Use the same immutable model commit for both runs. Replace MODEL_REV with the agreed commit, not a literal placeholder.
Download/cache the model before entering an offline allocation. Smoke first on the same items; then repeat on the full dev
split (default 78 items), and reserve the disjoint test split for confirmation.

```bash
MODEL_REV='REPLACE_WITH_AGREED_QWEN3_8B_COMMIT'
"$KVH_PYTHON" harness.py solutions/identity.py --revision "$MODEL_REV" --lengths 4096 --per-task 1 --out results/base-smoke.jsonl
"$KVH_PYTHON" harness.py solutions/v5.py --revision "$MODEL_REV" --lengths 4096 --per-task 1 --baseline results/base-smoke.jsonl --out results/v5-smoke.jsonl
"$KVH_PYTHON" tools/compare.py results/base-smoke.jsonl results/v5-smoke.jsonl
```

Use a unique output name per run. Save candidate commit/config, model/dataset revision, dependency versions, GPU,
item count, ratio, performance and worst latency in the experiment issue ([SHARING.md](SHARING.md)); do not commit raw data or output logs.
`tools/run.sh` uses the script's repo directory (override with `KVH_ROOT`), `KVH_PYTHON` or `venv/bin/python`,
and defaults to offline model access. `tools/bg.sh` only runs inside an existing approved allocation; it does not
authorize new GPU jobs. No real GPU or official 5090 validation has been performed for this setup change.
