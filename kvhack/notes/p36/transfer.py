"""Independent, in-band transfer panels for byte-paired public generation."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness, bench2, REV, items, validate, aggregate


def actual_length(tok, item):
    sep = "\u2063KVHSPLIT\u2063"
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": item["context"] + sep + item["question"]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, _ = prompt.split(sep)
    return len(tok(pre, add_special_tokens=False).input_ids)


def sources(panel):
    if panel == "ruler":
        for n in (4096, 8192, 16384):
            data = harness.load_items([n], 2, "kvh", 8)
            assert len(data) == 26
            for index in (5, 11, 13, 17, 19, 21, 23, 25):
                yield f"r{n // 1024}", data[index]
    elif panel in ("mrcr", "lb"):
        name = "mrcr" if panel == "mrcr" else "bench2"
        path = Path(os.environ["SB_DATA2"]) / name / f"{name}-validation.jsonl"
        rows = bench2.load_items(path, "validation")
        if panel == "mrcr":
            if len(rows) < 23:
                raise ValueError(f"Need at least 23 MRCR validation entries, found {len(rows)}")
            for index in (1, 6, 10, 15, 17, 22):
                yield panel, rows[index]
        else:
            for task in sorted({r["task"] for r in rows if r["task"].startswith("lb_")}):
                members = [r for r in rows if r["task"] == task]
                yield panel, members[min(1, len(members)-1)]
                if len(members) >= 4:
                    yield panel, members[3]
    else:
        raise ValueError(panel)


def select(panel, tok):
    panels = ("mrcr", "lb") if panel == "dialog" else (panel,)
    previous = [it for name in ("primary", "confirm") for _, it in items(name)]
    excluded = {harness.item_identity(it) for it in previous}
    contexts = {it["context"] for it in previous}
    todo = []
    seen = set()
    for name in panels:
        for shard, it in sources(name):
            n = actual_length(tok, it)
            print("source", shard, it["id"], n, flush=True)
            if not 4096 <= n <= 16384:
                continue
            key = harness.item_identity(it)
            assert key not in seen and key not in excluded
            if it["context"] in contexts:
                print("excluded repeated context", it["id"], flush=True)
                continue
            contexts.add(it["context"])
            seen.add(key)
            todo.append((shard, it, n))
    assert todo
    return todo


def main(panel, arms):
    start = time.monotonic()
    assert harness.PROTOCOL == "agnostic:mask=normal"
    out = Path("../out")
    print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(), flush=True)
    paths = {"full": "solutions/identity.py", "control": "control/compress.py"}
    paths.update({a: f"{a}/compress.py" for a in arms})
    hashes = {}
    for arm, path in paths.items():
        if arm == "full":
            continue
        dest = out / arm
        dest.mkdir()
        hashes[arm] = validate(Path(path).parent, dest)
    assert len({v["code"] for v in hashes.values()}) == len(hashes)
    (out / "hashes.json").write_text(json.dumps(hashes, indent=2))
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    todo = select(panel, tok)
    digest = hashlib.sha256("\n".join(harness.item_identity(it) for _, it, _ in todo).encode()).hexdigest()
    print("selected", len(todo), digest, flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(
        harness.MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="kvh",
        device_map="cuda", local_files_only=True).eval()
    assert (getattr(model.config, "_commit_hash", None) or REV) == REV
    enc = {a: harness.load_solution(p, model, tok) for a, p in paths.items()}
    dec = {a: harness.load_solution(p, None, None) for a, p in paths.items()}
    versions = [p._version for p in model.parameters()]
    rows = []
    with open(out / "pairs.jsonl", "x") as f:
        for shard, it, n in todo:
            group = {}
            for a in paths:
                torch.cuda.reset_peak_memory_stats()
                r = harness.run_item(model, tok, enc[a], dec[a], it)
                harness.check_hooks(model)
                assert [p._version for p in model.parameters()] == versions
                assert r["orig"] == 147456*n and r["n"] == n and r["nbytes"] > 0
                assert not getattr(enc[a], "seen", {})
                r.update(item_hash=harness.item_identity(it), shard=shard,
                         peak_gb=torch.cuda.max_memory_allocated()/2**30)
                if shard == "mrcr":
                    r["custom"] = bench2.mrcr_score(r["pred"], it["answer"], it.get("random_string_to_prepend", ""))
                elif shard == "lb":
                    r["custom"] = bench2.score_row(r["pred"], it["answer"])["token_f1"]
                group[a] = r
            for k in ("item_hash", "n", "orig", "answer", "id"):
                assert all(r[k] == group["full"][k] for r in group.values())
            rows.append(group)
            print(json.dumps(group, allow_nan=False), file=f, flush=True)
            print(shard, n, [r["score"] for r in group.values()], flush=True)
    report = aggregate(rows, paths)
    for shard, results in report.items():
        data = [g for g in rows if shard in ("all", "in_range", g["full"]["shard"])]
        for a, r in results.items():
            r["loss_vs_full"] = sum(g[a]["score"] < g["full"]["score"] for g in data)
            r["gain_vs_full"] = sum(g[a]["score"] > g["full"]["score"] for g in data)
            if shard in ("mrcr", "lb"):
                r["aux_sum"] = sum(g[a]["custom"] for g in data)
                full_aux = sum(g["full"]["custom"] for g in data)
                r["aux_relative"] = 100*r["aux_sum"]/full_aux if full_aux else None
                for reference in ("full", "control"):
                    r[f"aux_loss_vs_{reference}"] = sum(g[a]["custom"] < g[reference]["custom"] for g in data)
                    r[f"aux_gain_vs_{reference}"] = sum(g[a]["custom"] > g[reference]["custom"] for g in data)
            print(shard, a, "score P ratio worst peak losses gains changed aux",
                  *(r.get(k) for k in ("score", "P", "ratio", "slowest", "peak",
                                      "loss_vs_control", "gain_vs_control", "text_changes", "aux_sum")))
    summary = dict(panel=panel, items=digest, ids=[harness.item_identity(it) for _, it, _ in todo],
                   contexts=[hashlib.sha256(it["context"].encode()).hexdigest() for _, it, _ in todo],
                   hashes=hashes, gpu=torch.cuda.get_device_name(),
                   report=report, seconds=time.monotonic() - start)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("elapsed", summary["seconds"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
