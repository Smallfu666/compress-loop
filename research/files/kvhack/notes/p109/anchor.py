"""Run the unchanged ref758 handover once per archived public input. No label-based selection."""
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import ASSET
from notes.p101.replay import ROOT, OUT, SETS, REV, SRC, CODE, files, reference, harness, complete
from notes.p101.replay import ASSET as REFERENCE_ASSET


BASE = "2b3e83b3553c8ba5e1f1d00f39c885fa5b840e909df4298da06793a14856b5a6"


def total(rows):
    raw = sum(r["raw"] for r in rows)
    wire = sum(r["wire"] for r in rows)
    full = math.fsum(r["full"] for r in rows)
    score = math.fsum(r["score"] for r in rows)
    return dict(n=len(rows), full=full, score=score, P=score*100/full if full else None,
                raw=raw, wire=wire, ratio=raw/wire,
                wins=sum(r["score"] > r["full"] for r in rows),
                losses=sum(r["score"] < r["full"] for r in rows),
                worst=max(r["seconds"] for r in rows), peak=max(r["peak"] for r in rows),
                kept=[min(r["fraction"] for r in rows), max(r["fraction"] for r in rows)])


def run(part):
    start = time.monotonic()
    assert harness.PROTOCOL == "agnostic:mask=normal"
    pack = ROOT / "p109-ref758-1eeb98"
    folder = ROOT / "p29-primary" / "out"
    complete(folder)
    code = (pack / "compress.py").read_bytes()
    asset = (pack / "assets.pt").read_bytes()
    assert 0 < len(code) <= 1 << 20 and len(asset) == 100763271
    compile(code, "compress.py", "exec")
    hashes = dict(code=hashlib.sha256(code).hexdigest(), assets=hashlib.sha256(asset).hexdigest(),
                  code_bytes=len(code), asset_bytes=len(asset))
    del code, asset
    assert hashes["code"] == BASE and hashes["assets"] == ASSET
    baseline = files(SRC, CODE, REFERENCE_ASSET)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    todo = [record for panel in SETS[part] for record in reference(panel, tok, baseline)]
    ids = [harness.item_identity(it) for _, it, _, _ in todo]
    contexts = [hashlib.sha256(it["context"].encode()).hexdigest() for _, it, _, _ in todo]
    items = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    assert len(set(ids)) == len(set(contexts)) == len(todo)
    archive = ROOT / "p82-audit" / "out"
    complete(archive)
    assert items == json.loads((archive / "audit.json").read_text())["items"]["p82-"+part]
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="kvh", device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    enc = harness.load_solution(str(pack / "compress.py"), model, tok)
    dec = harness.load_solution(str(pack / "compress.py"), None, None)
    report = dict(part=part, hashes=hashes, items=items, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, transformers=transformers.__version__,
                  requested=len(todo), complete=False)
    rows = []
    for i, (shard, it, n, archived) in enumerate(todo):
        torch.cuda.reset_peak_memory_stats()
        r = harness.run_item(model, tok, enc, dec, it)
        peak = torch.cuda.max_memory_allocated()/2**30
        harness.check_hooks(model)
        assert [p._version for p in model.parameters()] == versions
        assert r["n"] == n and r["orig"] == n*147456 and 0 < r["nbytes"] <= r["orig"]*2
        assert r["score"] == harness.score(r["pred"], it["answer"], it["task"])
        assert 0 < r["kept_frac"] <= 1 and ids[i] == harness.item_identity(it)
        rows.append(dict(shard=shard, full=archived["full"]["score"], score=r["score"],
                         raw=r["orig"], wire=r["nbytes"], fraction=r["kept_frac"],
                         peak=peak, seconds=r["t_total"]))
        print("completed", i+1, flush=True)
    Path("scalars.json").write_text(json.dumps(dict(rows=rows, ids=ids, contexts=contexts), allow_nan=False))
    report.update(all=total(rows), seconds=time.monotonic()-start, complete=True)
    (OUT / "probe.json").write_text(json.dumps(report, indent=2, allow_nan=False))


def pool():
    rows, ids, contexts = [], set(), set()
    for part in SETS:
        path = ROOT / ("p109-"+part)
        complete(path / "out")
        meta = json.loads((path / "out/probe.json").read_text())
        saved = json.loads((path / "kvhack/scalars.json").read_text())
        assert meta["hashes"]["code"] == BASE and meta["hashes"]["assets"] == ASSET
        assert meta["complete"] and meta["all"] == total(saved["rows"])
        assert len(saved["rows"]) == len(saved["ids"]) == len(saved["contexts"])
        assert meta["items"] == hashlib.sha256("\n".join(saved["ids"]).encode()).hexdigest()
        rows.extend(saved["rows"])
        ids.update(saved["ids"])
        contexts.update(saved["contexts"])
    assert len(ids) == len(contexts) == len(rows) == 96
    result = total(rows)
    assert result["full"] == 51 and result["raw"] == 148610285568
    by_domain = {k: total([r for r in rows if r["shard"] in shards])
                 for k, shards in dict(ruler=("r4", "r8", "r16"), lb=("lb",), mrcr=("mrcr",)).items()}
    assert [a["n"] for a in by_domain.values()] == [33, 39, 24]
    (OUT / "probe.json").write_text(json.dumps(dict(all=result, domains=by_domain, complete=True),
                                              indent=2, allow_nan=False))


if __name__ == "__main__":
    pool() if sys.argv[1] == "pool" else run(sys.argv[1])
