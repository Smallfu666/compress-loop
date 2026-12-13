"""Compare full, first representative and dictionary group means, before quantization."""
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p40.screen import harness, REV, panel
from solutions.v52 import KVCompressor


def dictionary(width, mean):
    enc = KVCompressor(None, None)
    enc.width, enc.mean = width, mean
    return enc, KVCompressor(None, None)


def main():
    start = time.monotonic()
    assert harness.PROTOCOL == "agnostic:mask=normal"
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    seen = set()
    todo = []
    for it, n in panel(tok):
        if it["context"] not in seen:
            seen.add(it["context"])
            todo.append((it, n))
    assert len(todo) >= 10 and len({it["context"] for it, _ in todo}) == len(todo)
    print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(), len(todo), flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(
        harness.MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="kvh",
        device_map="cuda", local_files_only=True).eval()
    assert (getattr(model.config, "_commit_hash", None) or REV) == REV
    versions = [p._version for p in model.parameters()]
    arms = {"full": tuple(harness.load_solution("kvhack/solutions/identity.py", None, None) for _ in range(2)),
            "first2": dictionary(2, False), "mean2": dictionary(2, True), "mean4": dictionary(4, True)}
    groups = []
    with Path("out/pairs.jsonl").open("x") as f:
        for it, n in todo:
            group = {}
            for name, (encoder, decoder) in arms.items():
                torch.cuda.reset_peak_memory_stats()
                r = harness.run_item(model, tok, encoder, decoder, it)
                harness.check_hooks(model)
                assert [p._version for p in model.parameters()] == versions and r["orig"] == 147456*n
                assert r["kept_frac"] == 1 and n == r["n"] and r["nbytes"] > 0
                r.update(item_hash=harness.item_identity(it), peak=torch.cuda.max_memory_allocated()/2**30)
                group[name] = r
            assert group["first2"]["nbytes"] == group["mean2"]["nbytes"]
            for key in ("item_hash","orig","id","answer"):
                assert all(r[key] == group["full"][key] for r in group.values())
            groups.append(group)
            print(json.dumps(group, allow_nan=False), file=f, flush=True)
            print(n, [r["score"] for r in group.values()],
                  [round(r["orig"]/r["nbytes"], 2) for r in group.values()], flush=True)
    report = {}
    for name in arms:
        records = [g[name] for g in groups]
        score = math.fsum(r["score"] for r in records)
        report[name] = dict(score=score, count=len(records), peak=max(r["peak"] for r in records),
                            worst=max(r["t_total"] for r in records),
                            ratio=sum(r["orig"] for r in records)/sum(r["nbytes"] for r in records))
    denom = report["full"]["score"]
    for a, r in report.items():
        r["P"] = 100*r["score"]/denom if denom else None
        r["losses"] = sum(g[a]["score"] < g["full"]["score"] for g in groups)
    digest = hashlib.sha256("\n".join(g["full"]["item_hash"] for g in groups).encode()).hexdigest()
    summary = dict(report=report, items=digest, gpu=torch.cuda.get_device_name(), seconds=time.monotonic()-start)
    Path("out/summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
