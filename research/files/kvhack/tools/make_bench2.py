"""Build the LongBench-QA and SCBench item sets in the harness item format, with a fixed dev/validation/test split.

Item format is the one `tools/make_lb.py` writes (context, question, answer_prefix, answer, task, max_new_tokens)
plus the provenance the split needs (source id, context sha256, token count).  Length is measured with the
Qwen3-8B tokenizer on the item's whole context; the contest band is 4k-16k tokens.

SCBench has no task whose context fits that band: at the pinned revision the shortest one (scbench_many_shot)
starts at 18.6k Qwen3 tokens.  A task is therefore excluded, never truncated, and the measurement is written to
the manifest.  `--band 16000,32768` opts in to those longer tasks; nothing about the default 4k-16k set changes.

Run twice: every jsonl must come out byte-identical (no timestamps, no dict-order or filesystem-order input).
"""
import argparse
import hashlib
import json
import os
import urllib.request

SEED = "kvh-bench2"
BAND = (4096, 16384)
BUCKETS = 3
# Per task, in position order; the length buckets rotate every position, so each split sees every bucket.
SPLIT_SIZES = {"dev": 6, "validation": 6, "test": 12}
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data", "bench2")

TOKENIZER = {
    "repo": "Qwen/Qwen3-8B",
    "revision": "b968826d9c46dd6066d109eabc6255188de91218",
    "files": ["tokenizer.json"],
}
LONGBENCH = {
    "repo": "Xnhyacinth/LongBench",
    "revision": "944462f8d7475c8c153be22f890a299fe30254ee",
    "license": "MIT (dataset card tag); upstream THUDM/LongBench LICENSE MIT (c) 2023 THU-KEG & Zhipu AI",
}
SCBENCH = {
    "repo": "microsoft/SCBench",
    "revision": "283310bb8c5ba6909dd9a6b1be087d2937f76f6d",
    "license": "mit (dataset card tag)",
}
# The mirror already carries the official instruction prefix in `context` and the question intro in `question`,
# so the fields are copied verbatim instead of being rebuilt from the raw text.
LONGBENCH_TASKS = {
    "hotpotqa": 32,
    "2wikimqa": 32,
    "musique": 32,
    "qasper": 128,
    "narrativeqa": 128,
    "multifieldqa_en": 64,
    "passage_retrieval_en": 32,
}
# min_ctx = smallest context in Qwen3 tokens at the pinned revision, measured once with `--probe`; a task whose
# minimum is above the band is skipped before download, and every task that is used is measured again here.
SCBENCH_TASKS = {
    "scbench_many_shot": 18614,
    "scbench_mf": 30000,
    "scbench_repoqa": 65607,
    "scbench_repoqa_and_kv": 68320,
    "scbench_qa_eng": 69657,
    "scbench_choice_eng": 69657,
    "scbench_summary": 97297,
    "scbench_summary_with_needles": 97397,
    "scbench_prefix_suffix": 112096,
    "scbench_vt": 124529,
    "scbench_kv": 168768,
    "scbench_qa_chn": 22212,
}
SCBENCH_NEW = 16


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8", "surrogatepass")).hexdigest()


def rank_key(dataset, source_id):
    return hashlib.sha256(f"{SEED}|{dataset}|{source_id}".encode()).hexdigest()


def length_bucket(tokens, band=BAND, buckets=BUCKETS):
    lo, hi = band
    if not lo <= tokens <= hi:
        raise ValueError(f"{tokens} outside band {band}")
    return min(buckets - 1, (tokens - lo) * buckets // (hi - lo))


def split_at(position, sizes):
    """Split name for the n-th item of a task: dev, then validation, then test."""
    end = 0
    for name in ("dev", "validation", "test"):
        end += sizes[name]
        if position < end:
            return name
    raise ValueError(f"position {position} beyond {sum(sizes.values())}")


def select(candidates, sizes, band=BAND, buckets=BUCKETS):
    """Pick `sum(sizes)` items, rotating length buckets, then label them with a split.

    candidates: dicts with `tokens` and `rank`, already deduplicated.  Returned in position order, so
    [dev items][validation items][test items].  If a bucket runs dry the globally next-ranked unused item
    fills the slot; `short_buckets` names the buckets that could not fill their share.
    """
    ordered = sorted(candidates, key=lambda c: c["rank"])
    pools = [[] for _ in range(buckets)]
    for c in ordered:
        pools[length_bucket(c["tokens"], band, buckets)].append(c)
    used, out, short = set(), [], []
    for i in range(sum(sizes.values())):
        b = i % buckets
        pick = None
        while pools[b] and pick is None:
            c = pools[b].pop(0)
            if c["rank"] not in used:
                pick = c
        if pick is None:
            short.append(b)
            pick = next((c for c in ordered if c["rank"] not in used), None)
            if pick is None:
                break
        used.add(pick["rank"])
        out.append((pick, split_at(i, sizes)))
    return out, sorted(set(short))


MAX_PER_CONTEXT = 2


def dedupe(candidates, max_per_ctx=MAX_PER_CONTEXT):
    """One item per (context, question) pair, and at most `max_per_ctx` per context.

    LongBench narrativeqa repeats one story with ten questions; without the cap a single context would decide
    most of that task's score.  SCBench is the opposite by design - one context, many requests - so it passes
    max_per_ctx=None.
    """
    seen, per_ctx, out = set(), {}, []
    for c in sorted(candidates, key=lambda c: c["rank"]):
        key = (c["ctx_sha256"], sha256_text(c["question"]))
        if key in seen or (max_per_ctx is not None and per_ctx.get(c["ctx_sha256"], 0) >= max_per_ctx):
            continue
        seen.add(key)
        per_ctx[c["ctx_sha256"]] = per_ctx.get(c["ctx_sha256"], 0) + 1
        out.append(c)
    return out


def plan_sizes(available, base):
    """Per-task split sizes: the shared plan when the task has enough items, else the same 1:1:2 shape scaled down."""
    if available >= sum(base.values()):
        return dict(base)
    dev = max(1, available // 4)
    val = max(1, available // 4)
    return {"dev": dev, "validation": val, "test": available - dev - val}


def longbench_candidates(task, rows, count):
    out = []
    for row in rows:
        context = row["context"]
        tokens = count(context)
        out.append({
            "task": "lb_" + task,
            "source": "longbench",
            "source_id": row["_id"],
            "context": context,
            "question": row["question"],
            "answer_prefix": row["answer_prefix"],
            "answer": [str(a) for a in row["answers"]],
            "max_new_tokens": LONGBENCH_TASKS[task],
            "tokens": tokens,
            "ctx_sha256": sha256_text(context),
            "rank": rank_key("longbench/" + task, row["_id"]),
        })
    return out


def scbench_candidates(task, rows, count, decode):
    """First turn only: one context, one question, so the item fits the harness's single-request flow."""
    out = []
    for i, row in enumerate(rows):
        ctx = row.get("context")
        if isinstance(ctx, list):                       # scbench_mf ships token ids
            context, tokens = decode(ctx), len(ctx)
        elif isinstance(ctx, str):
            context, tokens = ctx, count(ctx)
        else:                                           # scbench_vt keeps the text in `input`
            context, tokens = row["input"], count(row["input"])
        turns = row["multi_turns"]
        first = turns[0]
        source_id = str(row.get("id", row.get("index", i)))
        out.append({
            "task": task,
            "source": "scbench",
            "source_id": source_id,
            "context": context,
            "question": first["input"],
            "answer_prefix": "",
            "answer": [str(first["answer"])],
            "max_new_tokens": SCBENCH_NEW,
            "turns": len(turns),
            "tokens": tokens,
            "ctx_sha256": sha256_text(context),
            "rank": rank_key("scbench/" + task, source_id),
        })
    return out


def item(rec, split):
    """Output row: the harness fields first, then provenance.  Key order is fixed for byte-stable output."""
    lo, hi = BAND
    return {
        "id": f"{rec['task']}-{rec['source_id']}",
        "task": rec["task"],
        "source": rec["source"],
        "source_id": rec["source_id"],
        "split": split,
        "length": f"{lo // 1000}k-{hi // 1000}k",
        "context": rec["context"],
        "question": rec["question"],
        "answer_prefix": rec["answer_prefix"],
        "answer": rec["answer"],
        "max_new_tokens": rec["max_new_tokens"],
        "ctx_tokens": rec["tokens"],
        "context_sha256": rec["ctx_sha256"],
        "question_sha256": sha256_text(rec["question"]),
    }


def build(candidates, sizes, band=BAND, buckets=BUCKETS, max_per_ctx=MAX_PER_CONTEXT):
    """Candidates of one task -> (items in position order, short_buckets)."""
    chosen, short = select(dedupe(candidates, max_per_ctx), sizes, band, buckets)
    return [item(rec, split) for rec, split in chosen], short


def fetch(url, path):
    if not os.path.exists(path):
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return sha256_text_bytes(open(path, "rb").read())


def sha256_text_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def load_tokenizer(data):
    from tokenizers import Tokenizer
    tok_dir = os.path.join(data, "tokenizer")
    os.makedirs(tok_dir, exist_ok=True)
    files = {}
    for name in TOKENIZER["files"]:
        path = os.path.join(tok_dir, name)
        url = f"https://huggingface.co/{TOKENIZER['repo']}/resolve/{TOKENIZER['revision']}/{name}"
        files[name] = fetch(url, path)
    tok = Tokenizer.from_file(os.path.join(tok_dir, TOKENIZER["files"][0]))
    return tok, files


def read_parquet(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return sha256_text_bytes(open(path, "rb").read())


def describe(rows, band):
    per = {}
    for r in rows:
        d = per.setdefault(r["task"], {"n": 0, "min": 10**9, "max": 0, "buckets": [0] * BUCKETS})
        d["n"] += 1
        d["min"] = min(d["min"], r["ctx_tokens"])
        d["max"] = max(d["max"], r["ctx_tokens"])
        d["buckets"][length_bucket(r["ctx_tokens"], band)] += 1
    return per


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=DATA, help="cache and output directory (gitignored under kvhack/data/)")
    ap.add_argument("--datasets", default="longbench,scbench")
    ap.add_argument("--band", default=f"{BAND[0]},{BAND[1]}", help="inclusive context token band")
    ap.add_argument("--sizes", default="", help="override per-task split sizes, e.g. 2,2,4 (dev,validation,test)")
    ap.add_argument("--only", default="", help="build only these tasks (smoke runs, not the fixed set)")
    ap.add_argument("--probe", action="store_true", help="only measure every source task's context lengths")
    a = ap.parse_args(argv)
    band = tuple(int(x) for x in a.band.split(","))
    sizes = dict(SPLIT_SIZES)
    if a.sizes:
        dev, val, test = (int(x) for x in a.sizes.split(","))
        sizes = {"dev": dev, "validation": val, "test": test}
    datasets = [d for d in a.datasets.split(",") if d]
    unknown = set(datasets) - {"longbench", "scbench"}
    if unknown:
        ap.error(f"unknown dataset {sorted(unknown)}")
    os.makedirs(os.path.join(a.data, "raw"), exist_ok=True)

    tok, tok_files = load_tokenizer(a.data)
    count = lambda s: len(tok.encode(s, add_special_tokens=False).ids)
    decode = lambda ids: tok.decode(ids)

    split_rows = {name: [] for name in sizes}
    sources, excluded, short_buckets = {}, [], {}
    for dataset in datasets:
        meta = LONGBENCH if dataset == "longbench" else SCBENCH
        table = LONGBENCH_TASKS if dataset == "longbench" else SCBENCH_TASKS
        sources[dataset] = dict(meta, files={}, tasks={})
        only = set(a.only.split(",")) if a.only else None
        for task in sorted(table):
            if only and task not in only:
                continue
            if not a.probe and dataset == "scbench" and table[task] > band[1]:
                excluded.append({"task": task, "reason": f"smallest context {table[task]} tokens > band {band[1]}"})
                print(f"{task:32s} excluded: {excluded[-1]['reason']}")
                continue
            path = os.path.join(a.data, "raw", f"{'lb' if dataset == 'longbench' else 'scbench'}_{task}.parquet")
            url = f"https://huggingface.co/datasets/{meta['repo']}/resolve/{meta['revision']}/{task}/test-00000-of-00001.parquet"
            file_sha = fetch(url, path)
            rows = read_parquet(path)
            cand = (longbench_candidates(task, rows, count) if dataset == "longbench"
                    else scbench_candidates(task, rows, count, decode))
            in_band = [c for c in cand if band[0] <= c["tokens"] <= band[1]]
            sources[dataset]["files"][task] = {"parquet_sha256": file_sha, "rows": len(rows),
                                               "in_band": len(in_band)}
            if a.probe:
                lens = sorted(c["tokens"] for c in cand)
                print(f"{task:32s} rows={len(rows):4d} min={lens[0]:7d} med={lens[len(lens) // 2]:7d} "
                      f"max={lens[-1]:7d} in_band={len(in_band):4d}")
                continue
            usable = dedupe(in_band, MAX_PER_CONTEXT if dataset == "longbench" else None)
            if len(usable) < 4:
                excluded.append({"task": task, "reason": f"only {len(usable)} distinct items in band"})
                print(f"{task:32s} excluded: {excluded[-1]['reason']}")
                continue
            task_sizes = plan_sizes(len(usable), sizes)
            items, short = build(usable, task_sizes, band,
                                 max_per_ctx=MAX_PER_CONTEXT if dataset == "longbench" else None)
            short_buckets[task] = short
            for r in items:
                split_rows[r["split"]].append(r)
            sources[dataset]["tasks"][task] = {"rows": len(rows), "in_band": len(in_band),
                                               "distinct": len(usable), "selected": len(items),
                                               "sizes": task_sizes, "short_buckets": short}
            print(f"{task:32s} rows={len(rows):4d} in_band={len(in_band):4d} distinct={len(usable):3d} "
                  f"selected={len(items):3d} sizes={task_sizes} short_buckets={short}")
    if a.probe:
        return 0

    manifest = {
        "seed": SEED,
        "band": list(band),
        "buckets": BUCKETS,
        "split_sizes_per_task": sizes,
        "split_order": "dev, validation, test",
        "tokenizer": dict(TOKENIZER, files_sha256=tok_files),
        "sources": sources,
        "excluded": excluded,
        "short_buckets": short_buckets,
        "files": {},
    }
    for name, rows in split_rows.items():
        rows.sort(key=lambda r: (r["task"], r["id"]))
        path = os.path.join(a.data, f"bench2-{name}.jsonl")
        sha = write_jsonl(path, rows)
        per = describe(rows, band)
        manifest["files"][name] = {"path": os.path.basename(path), "sha256": sha, "items": len(rows),
                                   "per_task": per}
        print(f"{name:11s} items={len(rows):3d} sha256={sha[:16]} tasks={len(per)}")
    with open(os.path.join(a.data, "bench2-manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"manifest {os.path.join(a.data, 'bench2-manifest.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
