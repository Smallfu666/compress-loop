"""Compare the exact P51 archive against uniform and variable lexical transforms."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness, REV, aggregate, bench2
from notes.p46.screen import panel_items
from notes.p51.fit import bundle
from solutions.v53 import geometry, split_tokens
from solutions.v53 import reflect

OUT = Path("../out")
CONTROL_SHA = "d651e7ba644f48d00adbe568c79222511dc6772416a4b39582eb7117ed8a2d6c"
ASSET_SHA = "e9f24d65269d2ec7b3edafdf0fbb2ac9ed2020be7eb29c4f7939d4fda3df1ddd"


def check_transform(ids):
    geo = geometry(split_tokens(ids, True))
    x = torch.randn(ids.shape[1]-1, 96, device=ids.device)
    z = reflect(x, geo)
    y = reflect(z, geo)
    assert (x-y).square().sum() / x.square().sum() < 1e-9
    assert (x.square().sum()/z.square().sum() - 1).abs() < 1e-5


def package(arm, source):
    dest = Path(arm)
    dest.mkdir()
    shutil.copyfile(source / "assets.pt", dest / "assets.pt")
    asset = (dest / "assets.pt").read_bytes()
    assert hashlib.sha256(asset).hexdigest() == ASSET_SHA and len(asset) <= 100<<20
    if arm == "control":
        code = (source / "compress.py").read_bytes()
        assert code == bundle() and hashlib.sha256(code).hexdigest() == CONTROL_SHA
    else:
        code = Path("solutions/v53.py").read_bytes() + b"\n\n" + Path("solutions/tcoder.py").read_bytes()
        if arm == "uniform":
            assert code.count(b"self.adaptive = True") == 1
            code = code.replace(b"self.adaptive = True", b"self.adaptive = False")
    assert len(code) <= 1<<20
    tree = ast.parse(code)
    compile(tree, "compress.py", "exec")
    assert all(isinstance(node, ast.Import) and all(a.name in ("torch", "math", "os") for a in node.names)
               for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)))
    assert any(isinstance(node, ast.ClassDef) and node.name == "KVCompressor" for node in tree.body)
    (dest / "compress.py").write_bytes(code)
    return dict(code=hashlib.sha256(code).hexdigest(), code_bytes=len(code), assets=ASSET_SHA, asset_bytes=len(asset))


def main(panel, source):
    start = time.monotonic()
    assert harness.PROTOCOL == "agnostic:mask=normal"
    job = Path.cwd().parents[1] / source
    fit = json.loads((job / "out/fit.json").read_text())
    assert fit["passed"]
    arms = ("control", "uniform", "adaptive")
    hashes = {arm: package(arm, job / "kvhack/p51_conditional") for arm in arms}
    assert len({v["code"] for v in hashes.values()}) == 3
    paths = {"full": "solutions/identity.py", **{k:f"{k}/compress.py" for k in arms}}
    print(panel, hashes, torch.__version__, transformers.__version__, torch.cuda.get_device_name(), flush=True)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    todo = panel_items(panel, tok)
    ids = [harness.item_identity(it) for _, it, _ in todo]
    contexts = [hashlib.sha256(it["context"].encode()).hexdigest() for _, it, _ in todo]
    assert len(set(ids)) == len(ids) == len(set(contexts))
    print("prefix lengths", [n for _, _, n in todo], flush=True)
    for _, it, n in todo:
        check_transform(tok(it["context"], return_tensors="pt", add_special_tokens=False).input_ids.cuda())
    check_transform(torch.zeros(1,16384,dtype=torch.long,device="cuda"))
    check_transform(torch.arange(16384,device="cuda")[None])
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
            rows.append(group)
            print(json.dumps(group, allow_nan=False), file=f, flush=True)
            print(shard, n, [r["score"] for r in group.values()],
                  [round(r["orig"]/r["nbytes"], 3) for r in group.values()], flush=True)
    report = aggregate(rows, paths)
    for shard in ("mrcr", "lb"):
        if shard in report:
            for a in paths:
                report[shard][a]["aux_sum"] = sum(r[a]["custom"] for r in rows if r[a]["shard"] == shard)
    total = report["all"]
    informative = total["full"]["score"] > 0
    passed = [a for a in ("uniform","adaptive") if informative and total[a]["P"] >= 95
              and total[a]["ratio"] > 200 and total[a]["score"] >= total["control"]["score"]
              and total[a]["peak"] <= 29 and total[a]["slowest"] < 60]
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
