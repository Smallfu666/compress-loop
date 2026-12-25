# Running the Qwen3-8B evaluation

[Project overview](../README.md) · [Measured results](../RESULTS.md) · [Contest rules](notes/official_rules.md) · [Research workflow](SHARING.md)

The [harness](harness.py) prefills the context, compresses the cache, measures the serialized packet and reconstructs the cache. It then supplies the question and generates an answer with greedy decoding. Compare each candidate with [identity](solutions/identity.py) on the same items.

| Goal | Start here |
|---|---|
| Inspect the official codec | [C7](notes/final-method.md) and its [implementation](solutions/v17_pca_allpos.py) |
| Reproduce the 307.31× public result | [p82tree and the external P82 files](notes/latent_residual/README.md#reproduce-p82tree) |
| Explore the 667.77× research codec | [Architecture and replay](notes/lag_pq/README.md) |
| Trace earlier experiments | [Research log](notes/log.md), [early submissions](notes/submissions.md) and [team archive](notes/team-archive/README.md) |

## GPU setup

Use a CUDA environment for the contest code. The root lockfile targets the separate CPU practice task. The [pinned research environment](notes/context_ar2/README.md#reproduction) lists model and data revisions alongside the tested packages. Cache the model and tokenizer before running offline. The repository excludes weights, datasets and fitted parameter files.

```text
$KVH_DATA/
  4096/test-00000-of-00001.parquet
  8192/test-00000-of-00001.parquet
  16384/test-00000-of-00001.parquet
  wikitext-2-raw-v1/train-00000-of-00001.parquet   # research codecs
  lb/items.jsonl                                  # optional LongBench subset
```

## Paired smoke test

From the repository root, set `KVH_DATA` to the data directory and `HF_HOME` to your model cache. Activate the GPU environment. The historical [v5 codec](solutions/v5.py) provides a quick check without an extra PCA file.

```bash
cd kvhack
export KVH_AGNOSTIC=1 KVH_MASKMODE=normal
unset KVH_SDPA
MODEL_REV=b968826d9c46dd6066d109eabc6255188de91218
mkdir -p results
run_dir=$(mktemp -d results/smoke.XXXXXX)
python harness.py solutions/identity.py --revision "$MODEL_REV" --lengths 4096 --per-task 1 --out "$run_dir/base.jsonl"
python harness.py solutions/v5.py --revision "$MODEL_REV" --lengths 4096 --per-task 1 --baseline "$run_dir/base.jsonl" --out "$run_dir/v5.jsonl"
python tools/compare.py "$run_dir/base.jsonl" "$run_dir/v5.jsonl"
```

For C7, set `KVH_PCA_ASSETS` to the [C4 basis](notes/final-method.md#assets-and-verification) and use `solutions/v17_pca_allpos.py` in a fresh run. Keep model, protocol and example order fixed. The [comparison tool](tools/compare.py) checks item identities and rejects incomplete comparisons by default. Use `--partial` only for diagnostics.

Run CPU contract tests from the repository root with `python -m unittest discover -s kvhack/tests`. For team experiments, follow the [GPU workflow](../.agents/skills/nano4/SKILL.md) and keep logs and raw data outside Git.
