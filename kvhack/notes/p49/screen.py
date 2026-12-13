"""Same bytes, same mask, different reconstruction. Public in-band generation on NCHC only."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness, REV, ASSET, aggregate
from notes.p36.transfer import select
from tools import bench2
from notes.p49.build import build

OUT = Path("../out")
ROOT = Path.cwd().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(train, expected):
    build()
    fitted = ROOT / train / "out"
    info = json.loads((fitted/"fit.json").read_text())
    assert info["passed"] and info["asset_sha"] == expected
    assert info["code_sha"] == digest(Path("healed/compress.py"))
    a = torch.load("carrier/assets.pt", weights_only=True, map_location="cpu")
    a["filter"] = torch.load(fitted / "filter.pt", weights_only=True, map_location="cpu")
    torch.save(a, "healed/assets.pt")
    assert digest(Path("healed/assets.pt")) == expected
    assert digest(Path("carrier/assets.pt")) == ASSET
    hashes = {}
    for name in ("carrier", "healed"):
        path, assets = Path(name)/"compress.py", Path(name)/"assets.pt"
        assert path.stat().st_size <= 1 << 20 and assets.stat().st_size <= 100 << 20
        tree = ast.parse(path.read_text())
        compile(tree, "compress.py", "exec")
        allowed = set(sys.stdlib_module_names) | {"torch", "transformers", "numpy", "triton",
                                                 "tokenizers", "safetensors", "accelerate", "huggingface_hub"}
        assert any(isinstance(node, ast.ClassDef) and node.name == "KVCompressor" for node in tree.body)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] in allowed for a in node.names)
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0 and node.module.split(".")[0] in allowed
        hashes[name] = dict(code=digest(path), assets=digest(assets),
                            code_bytes=path.stat().st_size, asset_bytes=assets.stat().st_size)
    return hashes


class Audit:
    def __init__(self, decoder):
        self.decoder = decoder

    def decompress(self, archive):
        assert set(archive) == {"pack2"}
        self.wire = hashlib.sha256(archive["pack2"].cpu().contiguous().numpy().tobytes()).hexdigest()
        cache = self.decoder.decompress(archive)
        self.visible = [m.cpu() for _, _, m in cache]
        return cache


def run(panel, train, expected):
    start = time.monotonic()
    assert harness.PROTOCOL == "agnostic:mask=normal"
    print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(), flush=True)
    hashes = prepare(train, expected)
    (OUT/"hashes.json").write_text(json.dumps(hashes, indent=2))
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    todo = select(panel, tok)
    ids = [harness.item_identity(it) for _, it, _ in todo]
    contexts = [hashlib.sha256(it["context"].encode()).hexdigest() for _, it, _ in todo]
    assert len(set(ids)) == len(ids) == len(set(contexts))
    print("eligible", len(ids), flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(
        harness.MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda", attn_implementation="kvh",
        local_files_only=True).eval()
    assert (getattr(model.config, "_commit_hash", None) or REV) == REV
    versions = [p._version for p in model.parameters()]
    modes = {"full": "solutions/identity.py", "control": "carrier/compress.py", "healed": "healed/compress.py"}
    enc = {a:harness.load_solution(path, model, tok) for a,path in modes.items()}
    dec = {a:harness.load_solution(path, None, None) for a,path in modes.items()}
    for arm in ("control", "healed"):
        dec[arm] = Audit(dec[arm])
    groups = []
    with (OUT/"pairs.jsonl").open("x") as f:
        for idx, (shard, it, n) in enumerate(todo):
            group = {}
            for a in modes:
                torch.cuda.reset_peak_memory_stats()
                r = harness.run_item(model, tok, enc[a], dec[a], it)
                harness.check_hooks(model)
                assert [p._version for p in model.parameters()] == versions and not getattr(enc[a], "seen", {})
                assert r["orig"] == n*147456 and r["n"] == n and r["nbytes"] > 0
                r.update(peak_gb=torch.cuda.max_memory_allocated()/2**30, item_hash=ids[idx], shard=shard)
                if shard == "mrcr":
                    r["custom"] = bench2.mrcr_score(r["pred"], it["answer"], it.get("random_string_to_prepend", ""))
                if shard == "lb":
                    r["custom"] = bench2.score_row(r["pred"], it["answer"])["token_f1"]
                group[a] = r
            assert group["control"]["nbytes"] == group["healed"]["nbytes"]
            assert dec["control"].wire == dec["healed"].wire
            assert len(dec["control"].visible) == len(dec["healed"].visible) == 36
            assert all(torch.equal(x,y) for x,y in zip(dec["control"].visible, dec["healed"].visible))
            groups.append(group)
            print(json.dumps(group, allow_nan=False), file=f, flush=True)
            print(shard, n, [r["score"] for r in group.values()], dec["control"].wire[:12], flush=True)
    report = aggregate(groups, modes)
    for shard, arms in report.items():
        data = [g for g in groups if shard in ("all", "in_range", g["full"]["shard"])]
        for name, r in arms.items():
            r["loss_vs_full"] = sum(g[name]["score"] < g["full"]["score"] for g in data)
            r["gain_vs_full"] = sum(g[name]["score"] > g["full"]["score"] for g in data)
            if shard in ("mrcr", "lb"):
                r["aux_sum"] = sum(g[name]["custom"] for g in data)
    r = report["all"]["healed"]
    ok = (r["P"] is not None and r["P"] >= 95 and r["ratio"] > 200 and r["slowest"] < 60
          and r["peak"] <= 29 and r["score"] > report["all"]["control"]["score"])
    summary = dict(panel=panel, ids=ids, contexts=contexts, hashes=hashes, report=report,
                   items=hashlib.sha256("\n".join(ids).encode()).hexdigest(), passed=ok,
                   gpu=torch.cuda.get_device_name(), seconds=time.monotonic()-start)
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(report["all"], ok, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
