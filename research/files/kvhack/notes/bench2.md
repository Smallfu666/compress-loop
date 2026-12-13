# bench2: LongBench QA and SCBench item sets for the harness

`tools/make_bench2.py` builds fixed dev/validation/test item files in the harness item format
(`context`, `question`, `answer_prefix`, `answer`, `task`, `max_new_tokens`); `tools/bench2.py` runs a
solution over them through `harness.run_item` (prefill, compress, torch.save/load, decompress, greedy decode)
and scores every item three ways. Data files are gitignored under `kvhack/data/bench2/`.

## Sources (pinned)

| what | repo | revision | license |
|---|---|---|---|
| items | `Xnhyacinth/LongBench` | `944462f8d7475c8c153be22f890a299fe30254ee` | MIT (dataset card tag); upstream `THUDM/LongBench` MIT (c) 2023 THU-KEG & Zhipu AI |
| items | `microsoft/SCBench` | `283310bb8c5ba6909dd9a6b1be087d2937f76f6d` | mit (dataset card tag) |
| tokenizer | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | apache-2.0 |

Only `tokenizer.json` is fetched from the model repo (`tokenizer.json` sha256
`aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`); no weights.
The seven LongBench parquet files come from the same mirror and revision the earlier
`kv1211-lb-bench` sample used, and their sha256 match it byte for byte:

| task | parquet sha256 | rows | in band |
|---|---|---|---|
| 2wikimqa | `3991da3c5941a575` | 200 | 173 |
| hotpotqa | `45ca5bef8183bb31` | 200 | 130 |
| multifieldqa_en | `77d19d2a01350653` | 150 | 110 |
| musique | `bfa56a6396733c02` | 200 | 46 |
| narrativeqa | `00d2faae1be9ecbd` | 200 | 61 |
| passage_retrieval_en | `ad747553d8c8f577` | 200 | 200 |
| qasper | `1586e8c1f741e6db` | 200 | 119 |

Length is measured with the Qwen3-8B tokenizer on the item's whole `context` field, band 4096-16384 tokens
inclusive (the contest band). The LongBench mirror already carries the official instruction prefix in
`context` and the question intro in `question`, so both are copied verbatim instead of being rebuilt.
`max_new_tokens` follows the official per-task budget (32/32/32/128/128/64/32), not the mirror column
(which is official + 20).

## Split

Seed `kvh-bench2`; per task the rank is `sha256('kvh-bench2|longbench/<task>|<_id>')` (SCBench:
`|scbench/<task>|<id>`), sorted ascending, then the items are taken while rotating the three length
buckets (4k-8k, 8k-12k, 12k-16k), so each split sees every bucket. Per task 6 dev, 6 validation, 12 test;
a task with fewer distinct items keeps the same 1:1:2 shape scaled down. Exact duplicates (same context and
same question) are dropped, and one context may contribute at most 2 items: LongBench narrativeqa repeats
one story with ten questions, which would otherwise decide that task's score. SCBench is the opposite by
design (one context, many requests), so it is exempt from that cap.

## Files

| file | items | sha256 |
|---|---|---|
| `data/bench2/bench2-dev.jsonl` | 39 | `5aa4e83942de96b1b68cf2f7b5af269b40d99fb36c71e81c5d77dd41e7604404` |
| `data/bench2/bench2-validation.jsonl` | 39 | `b49193153df752ac7da7a0a1bf02f4942df5743e2f0d78e66fa21f2b2da8655b` |
| `data/bench2/bench2-test.jsonl` | 78 | `6f9ee275cff52a4670731951fd184a38e792d084da54a474adc839c01d8bb119` |

Rebuilding must give the same sha256 (`tools/make_bench2.py` twice, then `sha256sum data/bench2/bench2-*.jsonl`).

## Task x length distribution

Bucket counts are `[4k-8k, 8k-12k, 12k-16k]`. Where a bucket is empty the task simply has no such contexts
(musique has two below 8k, passage_retrieval_en and narrativeqa none); the slot went to the next-ranked item and
`short_buckets` in `data/bench2/bench2-manifest.json` records which buckets were short.

### dev (39 items)

| task | n | context tokens | buckets |
|---|---|---|---|
| lb_2wikimqa | 6 | 4909..15188 | [2, 2, 2] |
| lb_hotpotqa | 6 | 6760..16081 | [2, 2, 2] |
| lb_multifieldqa_en | 6 | 4970..14884 | [2, 2, 2] |
| lb_musique | 6 | 6783..15221 | [2, 2, 2] |
| lb_narrativeqa | 3 | 11299..13492 | [0, 2, 1] |
| lb_passage_retrieval_en | 6 | 10771..14291 | [0, 3, 3] |
| lb_qasper | 6 | 4324..15867 | [3, 2, 1] |

### validation (39 items)

| task | n | context tokens | buckets |
|---|---|---|---|
| lb_2wikimqa | 6 | 5342..15178 | [2, 2, 2] |
| lb_hotpotqa | 6 | 5224..15818 | [2, 2, 2] |
| lb_multifieldqa_en | 6 | 5332..15612 | [2, 2, 2] |
| lb_musique | 6 | 8176..16276 | [1, 2, 3] |
| lb_narrativeqa | 3 | 8360..13492 | [0, 2, 1] |
| lb_passage_retrieval_en | 6 | 10782..14864 | [0, 2, 4] |
| lb_qasper | 6 | 4502..10698 | [4, 2, 0] |

### test (78 items)

| task | n | context tokens | buckets |
|---|---|---|---|
| lb_2wikimqa | 12 | 4895..16330 | [4, 4, 4] |
| lb_hotpotqa | 12 | 4611..15889 | [4, 4, 4] |
| lb_multifieldqa_en | 12 | 4355..14088 | [4, 4, 4] |
| lb_musique | 12 | 10636..16360 | [0, 2, 10] |
| lb_narrativeqa | 6 | 8360..12036 | [0, 6, 0] |
| lb_passage_retrieval_en | 12 | 11483..14905 | [0, 4, 8] |
| lb_qasper | 12 | 4416..10314 | [8, 4, 0] |

## SCBench: excluded from the 4k-16k set

Every public SCBench task is longer than the band at this revision; nothing is truncated to fit.
`make_bench2.py` re-measures any task it actually loads, and skips a task whose recorded minimum is already
above the band. Measured with the same tokenizer (min / median / max context tokens):

| task | rows | min | median | max |
|---|---|---|---|---|
| scbench_choice_eng | 58 | 69657 | 149003 | 745586 |
| scbench_kv | 100 | 168768 | 169082 | 169428 |
| scbench_many_shot | 54 | 18614 | 25808 | 26474 |
| scbench_mf | 100 | 30000 | 30000 | 30000 |
| scbench_prefix_suffix | 100 | 112096 | 112359 | 112635 |
| scbench_qa_chn | 35 | 22212 | 895945 | 4831282 |
| scbench_qa_eng | 69 | 69657 | 163712 | 745586 |
| scbench_repoqa | 88 | 65607 | 65974 | 72499 |
| scbench_repoqa_and_kv | 88 | 68320 | 69332 | 75891 |
| scbench_summary | 70 | 97297 | 104528 | 117806 |
| scbench_summary_with_needles | 70 | 97397 | 104628 | 117906 |
| scbench_vt | 90 | 124529 | 124539 | 124551 |

The loader is therefore exercised through an explicit wider band, which is not part of the 4k-16k set and
needs a GPU that can hold those caches:

```bash
# SCBench at its native length (first turn only: one context, one question, per the harness flow)
python tools/make_bench2.py --datasets scbench --band 16000,32768 --data data/bench2-scbench-32k
python tools/bench2.py --data data/bench2-scbench-32k --split dev --solution solutions/v5.py \
    --out results/bench2-scbench-dev.jsonl
```

SCBench items keep `source: scbench`, the first turn as `question`, its answer list, and the number of
turns in `turns`; the multi-turn remainder is not scored here.

## Scoring

Per item, against every reference (best wins):

- `substring`: normalised reference found in the normalised prediction (LongBench normalisation: lowercase,
  punctuation and articles dropped, whitespace collapsed).
- `token_f1`: token F1 over the same normalisation.
- `difflib`: `difflib.SequenceMatcher(None, pred, ref, autojunk=False).ratio()`.
- `judge`: the harness's own `score()` (lowercase containment for `qa*`/`lb_*`, hit fraction otherwise), kept
  so a bench2 row can be compared with a harness row.
- `mrcr`: 0 unless `random_string_to_prepend` is present and the prediction starts with it; then, without it, the ratio to the
  answer. A colleague's MRCR file is read as-is (`task` starting with `mrcr_`, same item fields).

The summary prints P per dataset and overall for each of the three scores,
`P = 100 * sum(score) / sum(baseline score)`, plus the worst dataset P per score, the total ratio
`sum(orig)/sum(nbytes)`, and the slowest item's `t_total`.

## Commands (GPU box, from `kvhack/`)

```bash
python -m pytest tests/test_bench2.py -q          # CPU, no model
python tools/bench2.py --check-only               # input + baseline hash check, no model
python tools/make_bench2.py                       # once; re-run must not change any sha256

# identity baseline over the same items (needed for P), then a candidate
python tools/bench2.py --solution solutions/identity.py --out results/bench2-identity-dev.jsonl
python tools/bench2.py --solution solutions/v5.py --out results/bench2-v5-dev.jsonl \
    --baseline results/bench2-identity-dev.jsonl
```

`--split` defaults to dev; the test file is only read with an explicit `--split test`. Keep
`KVH_AGNOSTIC` and the model revision identical between baseline and candidate.
