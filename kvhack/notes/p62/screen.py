"""Measure free generation with and without the charged transition code."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness, REV, aggregate, bench2
from notes.p58.panels import panel_items
from notes.p61.fit import SRC as DIR, ASSET, CODE
from notes.p62.fit import build
from notes.p60.basis import control

OUT = Path("../out")


def main(panel, source, candidate):
    start = time.monotonic()
    assert harness.PROTOCOL == "agnostic:mask=normal"
    job = Path.cwd().parents[1]/source
    fit = json.loads((job/"out/fit.json").read_text())
    assert fit["passed"] and fit["hashes"]["assets"]==candidate
    paths = {"full": "solutions/identity.py"}
    hashes = {}
    for arm, dest, expected in (("control",DIR,ASSET), ("corrected",job/"kvhack/corrected",candidate)):
        code = (dest/"compress.py").read_bytes()
        asset = (dest/"assets.pt").read_bytes()
        assert len(code)<=1<<20 and len(asset)<=100<<20
        sha = hashlib.sha256(code).hexdigest()
        if arm == "control":
            assert control(352)==code and sha==CODE
        else:
            assert code == build() and sha == fit["hashes"]["code"]
        assert hashlib.sha256(asset).hexdigest()==expected
        tree = ast.parse(code)
        compile(tree,"compress.py","exec")
        assert all(isinstance(node, ast.Import) and all(a.name in ("torch","math","os") for a in node.names)
                   for node in ast.walk(tree) if isinstance(node,(ast.Import,ast.ImportFrom)))
        assert any(isinstance(node,ast.ClassDef) and node.name=="KVCompressor" for node in tree.body)
        paths[arm] = str(dest/"compress.py")
        hashes[arm] = dict(code=sha,code_bytes=len(code),assets=expected,asset_bytes=len(asset))
    print(panel, hashes, torch.__version__, transformers.__version__, torch.cuda.get_device_name(), flush=True)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    todo = panel_items(panel, tok)
    ids = [harness.item_identity(it) for _, it, _ in todo]
    contexts = [hashlib.sha256(it["context"].encode()).hexdigest() for _, it, _ in todo]
    assert len(set(ids)) == len(ids) == len(set(contexts))
    if panel in ("pilot","confirm","lb","mrcr"):
        historical = json.loads((Path.cwd().parents[1]/("p56-"+panel)/"out/summary.json").read_text())
        assert historical["ids"]==ids and historical["contexts"]==contexts
    print("prefix lengths", [n for _, _, n in todo], flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(
        harness.MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="kvh",
        device_map="cuda", local_files_only=True).eval()
    assert (getattr(model.config, "_commit_hash", None) or REV) == REV
    versions = [p._version for p in model.parameters()]
    runners = {key: (harness.load_solution(path, model, tok), harness.load_solution(path, None, None))
               for key, path in paths.items()}
    rows = []
    with (OUT / "pairs.jsonl").open("x") as f:
        for i, (shard, it, n) in enumerate(todo):
            group = {}
            for arm, (enc, dec) in runners.items():
                torch.cuda.reset_peak_memory_stats()
                row = harness.run_item(model, tok, enc, dec, it)
                harness.check_hooks(model)
                assert [p._version for p in model.parameters()] == versions
                assert row["orig"] == 147456 * n and row["n"] == n and row["nbytes"] > 0
                assert row["kept_frac"] == 1 and not getattr(enc, "seen", {})
                row.update(item_hash=ids[i], shard=shard, peak_gb=torch.cuda.max_memory_allocated()/2**30)
                if shard == "mrcr":
                    row["custom"] = bench2.mrcr_score(row["pred"], it["answer"], it.get("random_string_to_prepend", ""))
                elif shard == "lb":
                    row["custom"] = bench2.score_row(row["pred"], it["answer"])["token_f1"]
                group[arm] = row
            for key in ("item_hash", "n", "orig", "answer", "id"):
                assert all(r[key] == group["full"][key] for r in group.values())
            assert group["corrected"]["nbytes"]>group["control"]["nbytes"]>=1
            rows.append(group)
            print(json.dumps(group, allow_nan=False), file=f, flush=True)
            print(shard, n, [r["score"] for r in group.values()],
                  group["corrected"]["orig"]/group["corrected"]["nbytes"], flush=True)
    report = aggregate(rows, paths)
    for shard in ("mrcr", "lb"):
        if shard in report:
            for a in paths:
                report[shard][a]["aux_sum"] = sum(r[a]["custom"] for r in rows if r[a]["shard"] == shard)
    total = report["all"]
    r = total["corrected"]
    informative = total["full"]["score"] > 0
    passed = (informative and r["P"] >= 95 and r["ratio"] > 200 and r["score"] >= total["control"]["score"]
              and r["peak"] <= 29 and r["slowest"] < 60)
    for a in paths:
        total[a]["loss_vs_full"] = sum(row[a]["score"] < row["full"]["score"] for row in rows)
        total[a]["gain_vs_full"] = sum(row[a]["score"] > row["full"]["score"] for row in rows)
    meta = dict(panel=panel, ids=ids, contexts=contexts, items=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                hashes=hashes, report=report, informative=informative, passed=passed,
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__,
                seconds=time.monotonic()-start)
    print(total, "advance", passed, flush=True)
    (OUT/"summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
