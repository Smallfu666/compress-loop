"""Locked two-codec generation on the other team's panel, independent of task labels."""
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p36.transfer import actual_length
from notes.p82.replay import ROOT, OUT, REV, PACK, digest, complete, harness


def total(rows):
    def summed(k):
        return math.fsum(x[k] for x in rows)
    raw, wire = int(summed("raw")), int(summed("wire"))
    full, score = summed("identity"), summed("score")
    return dict(n=len(rows), raw=raw, wire=wire, ratio=raw/wire, full=full, score=score,
                P=100*score/full if full else None,
                wins=sum(x["score"]-x["identity"] >= .25 for x in rows),
                losses=sum(x["identity"]-x["score"] >= .25 for x in rows),
                severe=sum(x["identity"] >= .75 and x["score"] <= .25 for x in rows),
                worst=max(x["seconds"] for x in rows), peak=max(x["peak"] for x in rows),
                lengths=[min(x["n"] for x in rows), max(x["n"] for x in rows)])


def run(items, tok, label):
    assert harness.PROTOCOL == "agnostic:mask=normal"
    hashes = digest()
    folder = ROOT / "p82-audit" / "out"
    complete(folder)
    audit = json.loads((folder / "audit.json").read_text())
    assert hashes == audit["check"]["hashes"] and audit["count"] == 96
    ids = [harness.item_identity(it) for it in items]
    assert len(set(ids)) == len(items)
    start = time.monotonic()
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="kvh", device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    pairs = [(harness.load_solution(p, model, tok), harness.load_solution(p, None, None))
             for p in ("solutions/identity.py", str(PACK / "compress.py"))]
    report = dict(label=label, requested=len(items), gpu=torch.cuda.get_device_name(), hashes=hashes,
                  torch=torch.__version__, transformers=transformers.__version__, complete=False,
                  items=hashlib.sha256("\n".join(ids).encode()).hexdigest())
    rows = []
    def write():
        (OUT / "probe.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    write()
    # Keep only scalar paired scores and input fingerprints on the cluster for future joins.
    with Path("scores.jsonl").open("x") as log:
        for i, it in enumerate(items):
            n = actual_length(tok, it)
            values = []
            for enc, dec in pairs:
                torch.cuda.reset_peak_memory_stats()
                r = harness.run_item(model, tok, enc, dec, it)
                peak = torch.cuda.max_memory_allocated()/2**30
                harness.check_hooks(model)
                assert [p._version for p in model.parameters()] == versions
                assert r["n"] == n and r["orig"] == 147456*n and r["kept_frac"] == 1
                assert r["score"] == harness.score(r["pred"], it["answer"], it["task"])
                assert 0 < r["nbytes"] <= r["orig"] * 2
                values.append(r["score"])
            row = dict(id=it["id"], item_hash=ids[i], task=it["task"], length=it["length"],
                       n=n, raw=r["orig"], wire=r["nbytes"], identity=values[0], score=values[1],
                       seconds=r["t_total"], peak=peak)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            rows.append(row)
            report["all"] = total(rows)
            report["seconds"] = time.monotonic()-start
            write()
            print("completed", len(rows), flush=True)
    report["complete"] = True
    write()


if __name__ == "__main__":
    length = int(sys.argv[1])
    assert length in (4096, 8192, 16384)
    data = harness.load_items([length], 2, "kvh", 8)
    assert len(data) == 26
    tokenizer = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    run(data, tokenizer, str(length))
