"""Verify the team's frozen hook and compare on the paired 39-case RULER split."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import REV, harness
from notes.p36.transfer import actual_length

ROOT = Path.cwd().parents[1] / "p106-frozen-1a087a83"
OUT = Path("../out")
ASSET = "f1ced1ca0886e54a909253f11d1de82d54aafe2518c5919845caa88ffa485d86"


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(file, expected):
    assert harness.PROTOCOL == "agnostic:mask=normal"
    assert not any(k.startswith(("KVH_PCA_", "KVH_H_")) for k in os.environ)
    assert file.parent == ROOT and checksum(file) == expected
    asset = ROOT / "assets.pt"
    assert asset.stat().st_size == 90565941 and checksum(asset) == ASSET


@torch.no_grad()
def hook(file, sha):
    inputs(file, sha)
    comp = harness.load_solution(str(file), None, None)
    assert comp.w is not None
    def hidden(heads):
        return torch.zeros(1, heads, 4096, 128, device="cuda", dtype=torch.bfloat16)
    h = torch.zeros(1, 4096, 4096, device="cuda", dtype=torch.bfloat16)
    try:
        comp.observe_prefill(0, h, hidden(32), hidden(8), hidden(8))
    except AttributeError as exc:
        if exc.name != "ref":
            raise
        return "AttributeError: missing ref"
    return "ok"


def aggregate(rows):
    full = math.fsum(r["identity"] for r in rows)
    score = math.fsum(r["score"] for r in rows)
    raw, wire = (sum(r[k] for r in rows) for k in ("raw", "wire"))
    return dict(count=len(rows), full=full, score=score, P=score*100/full if full else None,
                wins=sum(r["score"] > r["identity"] for r in rows),
                losses=sum(r["score"] < r["identity"] for r in rows),
                raw=raw, wire=wire, ratio=raw/wire, peak=max(r["peak"] for r in rows),
                worst=max(r["seconds"] for r in rows), n_min=min(r["n"] for r in rows),
                n_max=max(r["n"] for r in rows), uniform=sum(r["n"] <= 12000 for r in rows))


def run(name, sha):
    file = ROOT / name
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__,
                  code=sha, asset=ASSET, hook=hook(file, sha), completed=False)
    def write():
        (OUT / "probe.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    write()
    if result["hook"] != "ok" or name.startswith("original"):
        return
    tick = time.monotonic()
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="kvh", device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    codecs = [(harness.load_solution(s, model, tok), harness.load_solution(s, None, None))
              for s in ("solutions/identity.py", str(file))]
    items = harness.load_items([4096, 8192, 16384], 1, "kvh", 8)
    ids = [harness.item_identity(it) for it in items]
    assert len(set(ids)) == len(items) == 39
    result["items"] = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    rows = result["rows"] = []
    for i, it in enumerate(items):
        n = actual_length(tok, it)
        result["current"] = [it["length"], it["task"], n]
        write()
        marks = []
        for enc, dec in codecs:
            torch.cuda.reset_peak_memory_stats()
            r = harness.run_item(model, tok, enc, dec, it)
            peak = torch.cuda.max_memory_allocated() / 2**30
            harness.check_hooks(model)
            assert [p._version for p in model.parameters()] == versions
            assert not getattr(enc, "seen", {}) and r["kept_frac"] == 1
            assert r["n"] == n and r["orig"] == 147456*n and 0 < r["nbytes"] <= 2*r["orig"]
            assert r["score"] == harness.score(r["pred"], it["answer"], it["task"])
            marks.append(r["score"])
        rows.append(dict(length=it["length"], task=it["task"], n=n, identity=marks[0],
                         score=marks[1], raw=r["orig"], wire=r["nbytes"], peak=peak, seconds=r["t_total"]))
        result["totals"] = aggregate(rows)
        result["by_length"] = {k: aggregate([row for row in rows if row["length"] == k])
                               for k in sorted({row["length"] for row in rows})}
        write()
        print("complete", i+1, flush=True)
    result["seconds"] = time.monotonic() - tick
    result["completed"] = True
    del result["current"]
    write()


if __name__ == "__main__":
    run(*sys.argv[1:])
