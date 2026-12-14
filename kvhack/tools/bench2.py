"""Run a kvhack solution on bench2 items: LongBench QA, SCBench, or a colleague's MRCR file in the same format.

Items come from `tools/make_bench2.py`.  Prefill, compress, torch.save, torch.load, decompress and greedy decode
are imported from `harness.py` (`run_item`), so the question is fed only after decompress and a bench2 score is
comparable with a harness score.  Scoring is reported three ways - substring, token F1, difflib ratio - and for
MRCR items that carry `random_string_to_prepend`, in the original MRCR form.

`--split` defaults to dev; the test file is only read when `--split test` is passed explicitly.  `--check-only`
validates the input (and a baseline, if given) without loading a model.
"""
import argparse
import difflib
import json
import math
import os
import re
import string
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KVH = os.path.dirname(HERE)
if KVH not in sys.path:
    sys.path.insert(0, KVH)

DATA = os.path.join(KVH, "data", "bench2")
REQUIRED = ("id", "task", "context", "question", "answer_prefix", "answer", "max_new_tokens")
METRICS = ("substring", "token_f1", "difflib")
_PUNCT = set(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_WS = re.compile(r"\s+")


def normalize(s):
    """LongBench-style normalisation: lowercase, drop punctuation and articles, collapse whitespace."""
    t = "".join(ch for ch in s.lower() if ch not in _PUNCT)
    return _WS.sub(" ", _ARTICLES.sub(" ", t)).strip()


def word_f1(pred, ref):
    p, g = normalize(pred).split(), normalize(ref).split()
    if not g:
        raise ValueError("empty reference after normalisation")
    if not p:
        return 0.0
    common = {}
    for tok in g:
        common[tok] = common.get(tok, 0) + 1
    same = 0
    for tok in p:
        if common.get(tok):
            common[tok] -= 1
            same += 1
    if not same:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def difflib_ratio(pred, ref):
    a, b = normalize(pred), normalize(ref)
    if not b:
        raise ValueError("empty reference after normalisation")
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def substring_hit(pred, ref):
    nref = normalize(ref)
    if not nref:
        raise ValueError("empty reference after normalisation")
    return float(nref in normalize(pred))


def score_row(pred, answers):
    """Three scores for one item; a reference that normalises to nothing is an error, not a zero."""
    if not answers:
        raise ValueError("empty reference list")
    out = {"substring": max(substring_hit(pred, a) for a in answers),
           "token_f1": max(word_f1(pred, a) for a in answers),
           "difflib": max(difflib_ratio(pred, a) for a in answers)}
    for k, v in out.items():
        if not math.isfinite(v) or not 0.0 <= v <= 1.0:
            raise ValueError(f"{k} out of range: {v!r}")
    return out


def mrcr_score(pred, answers, prefix):
    """openai/mrcr's grade(): 0 unless the prediction starts with the requested string, which is then not scored."""
    if not prefix or not pred.startswith(prefix):
        return 0.0
    body = pred.removeprefix(prefix)
    return max(difflib.SequenceMatcher(None, body, a.removeprefix(prefix)).ratio() for a in answers)


def attach_hashes(rows):
    """The harness item hash, so a baseline from another file can be matched item by item."""
    from harness import item_identity
    for r in rows:
        r["item_hash"] = item_identity(r)
    return rows


def check_baseline(base_rows, rows):
    """Every run item must exist in the baseline with the same item hash.  Extra baseline items are coverage, not error."""
    base = {}
    for r in base_rows:
        if r["id"] in base:
            raise ValueError(f"duplicate item in baseline: {r['id']}")
        if not r.get("item_hash"):
            raise ValueError("baseline row without item_hash; rerun the baseline with bench2.py")
        lacking = [k for k in METRICS if k not in r]
        if lacking:
            raise ValueError(f"baseline row {r['id']} lacks {lacking}; rerun the baseline with bench2.py")
        base[r["id"]] = r
    if not base:
        raise ValueError("empty baseline")
    for r in rows:
        if r["id"] not in base:
            raise ValueError(f"item missing from baseline: {r['id']}")
        if base[r["id"]]["item_hash"] != r["item_hash"]:
            raise ValueError(f"item_hash differs for {r['id']}: the baseline was scored on other items")
    return f"{len(rows)}/{len(base)}"


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def resolve(a):
    """Item file: an explicit path, or bench2-<split>.jsonl under --data.  A test file needs an explicit --split."""
    if os.path.isdir(a.data):
        name = f"bench2-{a.split or 'dev'}.jsonl"
        path = os.path.join(a.data, name)
        if a.split is None and not os.path.exists(path):
            raise SystemExit(f"{path} not found; build it with tools/make_bench2.py")
        return path
    if a.split is None and a.data.endswith("-test.jsonl"):
        raise SystemExit("refusing to run the test file without an explicit --split test")
    return a.data


def load_items(path, split=None):
    rows = load_rows(path)
    if split:
        rows = [r for r in rows if r.get("split", split) == split]
    if not rows:
        raise SystemExit(f"no items in {path}")
    seen = set()
    for r in rows:
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            raise SystemExit(f"{path}: item {r.get('id')!r} lacks {missing}")
        if r["id"] in seen:
            raise SystemExit(f"{path}: duplicate id {r['id']}")
        seen.add(r["id"])
        if not isinstance(r["answer"], list) or not r["answer"]:
            raise SystemExit(f"{path}: item {r['id']} needs a non-empty answer list")
        r["answer"] = [str(x) for x in r["answer"]]
        r.setdefault("source", r["task"].split("_")[0])
        r.setdefault("length", f"{r.get('ctx_tokens', '?')}tok")
    return rows


def summarize(rows, base):
    """Per-dataset and overall P for every metric, plus the worst group and the compression ratio."""
    out = {"items": len(rows), "ratio": sum(r["orig"] for r in rows) / sum(r["nbytes"] for r in rows),
           "max_t": max(r["t_total"] for r in rows), "by_dataset": {}, "P": {}, "mean": {},
           "worst_by_metric": {}, "coverage": None}
    if base:
        out["coverage"] = f"{len(rows)}/{len(base)}"
    groups = {}
    for r in rows:
        g = groups.setdefault(r["source"], {"n": 0, "orig": 0, "nbytes": 0, "score": {}, "base": {}})
        g["n"] += 1
        g["orig"] += r["orig"]
        g["nbytes"] += r["nbytes"]
        for k in METRICS:
            g["score"][k] = g["score"].get(k, 0.0) + r[k]
            g["base"][k] = g["base"].get(k, 0.0) + (base[r["id"]][k] if base else 0.0)
    totals = {k: 0.0 for k in METRICS}
    base_totals = {k: 0.0 for k in METRICS}
    for name, g in sorted(groups.items()):
        entry = {"n": g["n"], "ratio": g["orig"] / g["nbytes"], "mean": {}, "P": {}}
        for k in METRICS:
            entry["mean"][k] = g["score"][k] / g["n"]
            totals[k] += g["score"][k]
            base_totals[k] += g["base"][k]
            entry["P"][k] = round(100 * g["score"][k] / g["base"][k], 2) if base and g["base"][k] else None
        out["by_dataset"][name] = entry
    for k in METRICS:
        out["mean"][k] = totals[k] / len(rows)
        out["P"][k] = round(100 * totals[k] / base_totals[k], 2) if base and base_totals[k] else None
        ranked = [(v["P"][k], name) for name, v in out["by_dataset"].items() if v["P"][k] is not None]
        out["worst_by_metric"][k] = {"P": min(ranked)[0], "dataset": min(ranked)[1]} if ranked else None
    return out


def print_summary(summ):
    for name, g in summ["by_dataset"].items():
        p = " ".join(f"{k}={v:.1f}" if v is not None else f"{k}=n/a" for k, v in g["P"].items())
        print(f"{name:12s} n={g['n']:3d} ratio={g['ratio']:6.2f} {p}")
    p = " ".join(f"{k}={v:.1f}" if v is not None else f"{k}=n/a" for k, v in summ["P"].items())
    print(f"{'ALL':12s} n={summ['items']:3d} ratio={summ['ratio']:6.2f} {p} max_t={summ['max_t']:.1f}s")


def parser():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=DATA, help="bench2 directory or an item jsonl (e.g. an MRCR file)")
    ap.add_argument("--split", default=None, choices=("dev", "validation", "test"),
                    help="split to read from --data when it is a directory; default dev, test only on request")
    ap.add_argument("--solution", default="", help="compress.py to score; required unless --check-only")
    ap.add_argument("--out", default="", help="per-item jsonl to write; required unless --check-only")
    ap.add_argument("--baseline", default="", help="identity jsonl over the same items, for P")
    ap.add_argument("--summary", default="", help="summary json path (default: <out>.summary.json)")
    ap.add_argument("--tasks", default="", help="comma-separated task filter")
    ap.add_argument("--limit", type=int, default=0, help="stop after N items (smoke runs only)")
    ap.add_argument("--revision", default="main", help="HF revision for the model and tokenizer; pin it for comparable runs")
    ap.add_argument("--check-only", action="store_true", help="validate the items (and baseline hashes) without a model")
    return ap


def main(argv=None):
    ap = parser()
    a = ap.parse_args(argv)
    path = resolve(a)
    rows = load_items(path, a.split)
    if a.tasks:
        wanted = set(a.tasks.split(","))
        rows = [r for r in rows if r["task"] in wanted]
        if not rows:
            raise SystemExit(f"no items for tasks {sorted(wanted)}")
    if a.limit:
        rows = rows[:a.limit]
    base_rows = load_rows(a.baseline) if a.baseline else []
    if a.check_only:
        if a.baseline:
            attach_hashes(rows)
            try:
                coverage = check_baseline(base_rows, rows)
            except ValueError as e:
                raise SystemExit(f"baseline rejected: {e}")
            print(f"baseline matches: {coverage}")
        tasks = {}
        for r in rows:
            tasks.setdefault(r["task"], []).append(r.get("ctx_tokens"))
        for t, lens in sorted(tasks.items()):
            known = [n for n in lens if isinstance(n, int)]
            span = f"{min(known)}..{max(known)}" if known else "unknown"
            print(f"{t:28s} n={len(lens):3d} ctx_tokens={span}")
        print(f"{path}: {len(rows)} items, {len(tasks)} tasks, split={a.split or 'dev (default)'}")
        return 0
    if not a.solution or not a.out:
        ap.error("--solution and --out are required unless --check-only")

    import torch
    import harness
    from transformers import AutoModelForCausalLM, AutoTokenizer

    attach_hashes(rows)
    base = {}
    if a.baseline:
        try:
            coverage = check_baseline(base_rows, rows)
        except ValueError as e:
            raise SystemExit(f"baseline rejected: {e}")
        base = {r["id"]: r for r in base_rows}
        print(f"baseline matches: {coverage}")
    tok = AutoTokenizer.from_pretrained(harness.MODEL, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=a.revision, dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation="kvh").eval()
    revision = getattr(model.config, "_commit_hash", None) or a.revision
    protocol = f"{harness.PROTOCOL}:model={harness.MODEL}@{revision}"
    comp_c = harness.load_solution(a.solution, model, tok)
    comp_d = harness.load_solution(a.solution, model, tok)
    harness.check_hooks(model)
    out_rows = []
    with open(a.out, "w", encoding="utf-8") as f:
        for it in rows:
            torch.cuda.reset_peak_memory_stats()
            r = harness.run_item(model, tok, comp_c, comp_d, it)
            r["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
            r["ratio"] = r["orig"] / r["nbytes"]
            r.update(item_hash=it["item_hash"], split=it.get("split"), source=it["source"],
                     ctx_tokens=it.get("ctx_tokens"), protocol=protocol)
            r.update(score_row(r["pred"], it["answer"]))
            r["mrcr"] = mrcr_score(r["pred"], it["answer"], it.get("random_string_to_prepend", ""))
            out_rows.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{r['id'][:40]:40s} n={r['n']:6d} ratio={r['ratio']:7.2f} sub={r['substring']:.2f} "
                  f"f1={r['token_f1']:.2f} dif={r['difflib']:.2f} t={r['t_total']:.1f}s", flush=True)
    summ = summarize(out_rows, base)
    print_summary(summ)
    summary_path = a.summary or os.path.splitext(a.out)[0] + ".summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1, sort_keys=True)
        f.write("\n")
    print("SUMMARY " + json.dumps(summ, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
