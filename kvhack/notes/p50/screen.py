"""Transfer screen with byte-identity checks at every original sequence position."""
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
from notes.p46.screen import panel_items

OUT = Path("../out")


class Check:
    def __init__(self, dec):
        self.dec = dec

    def decompress(self, archive):
        bits, side, scale = archive
        h = hashlib.sha256()
        for tensor in (bits, *side, scale):
            h.update(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        self.digest = h.hexdigest()
        return self.dec.decompress(archive)


def main(panel, source, expected):
    start = time.monotonic()
    assert harness.PROTOCOL == "agnostic:mask=normal"
    job = Path.cwd().parents[1] / source
    fit = json.loads((job / "out/fit.json").read_text())
    assert fit["passed"] and fit["assets"] == expected
    dest = job / "kvhack/synthesis"
    blob = (dest / "compress.py").read_bytes()
    assert blob == Path("solutions/v50.py").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == fit["code"]
    asset = (dest / "assets.pt").read_bytes()
    assert len(asset) <= 100 << 20 and hashlib.sha256(asset).hexdigest() == expected
    assert len(blob) <= 1 << 20
    tree = ast.parse(blob)
    compile(tree, "compress.py", "exec")
    assert all(isinstance(node, ast.Import) and all(a.name in ("torch","os") for a in node.names)
               for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)))
    assert any(isinstance(node, ast.ClassDef) and node.name=="KVCompressor" for node in tree.body)
    digest = hashlib.sha256(blob).hexdigest()
    print(panel, digest, len(blob), torch.__version__, transformers.__version__, torch.cuda.get_device_name(), flush=True)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    todo = panel_items(panel, tok)
    ids = [harness.item_identity(it) for _, it, _ in todo]
    contexts = [hashlib.sha256(it["context"].encode()).hexdigest() for _, it, _ in todo]
    assert len(set(ids)) == len(ids) == len(set(contexts))
    print("prefix lengths", [n for _, _, n in todo], flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(
        harness.MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="kvh",
        device_map="cuda", local_files_only=True).eval()
    assert (getattr(model.config, "_commit_hash", None) or REV) == REV
    versions = [p._version for p in model.parameters()]
    modes = {"full": None, "control": "central", "synthesis": "synthesis"}
    runners = {}
    for arm, mode in modes.items():
        path = str(dest / "compress.py") if mode else "solutions/identity.py"
        enc = harness.load_solution(path, model, tok)
        dec = harness.load_solution(path, None, None)
        if arm == "control":
            enc.mode = mode
            dec.mode = mode
        if arm == "synthesis":
            assert enc.mode == "synthesis"
        runners[arm] = enc, Check(dec) if mode else dec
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
            assert group["synthesis"]["nbytes"] == group["control"]["nbytes"]
            assert runners["synthesis"][1].digest == runners["control"][1].digest
            for key in ("item_hash", "n", "orig", "answer", "id"):
                assert all(r[key] == group["full"][key] for r in group.values())
            rows.append(group)
            print(json.dumps(group, allow_nan=False), file=f, flush=True)
            print(shard, n, [r["score"] for r in group.values()],
                  group["synthesis"]["orig"]/group["synthesis"]["nbytes"], flush=True)
    report = aggregate(rows, modes)
    for shard in ("mrcr", "lb"):
        if shard in report:
            for a in modes:
                report[shard][a]["aux_sum"] = sum(r[a]["custom"] for r in rows if r[a]["shard"] == shard)
    total = report["all"]
    r = total["synthesis"]
    informative = total["full"]["score"] > 0
    passed = (informative and r["P"] >= 95 and r["ratio"] > 200 and r["score"] > total["control"]["score"]
              and r["peak"] <= 29 and r["slowest"] < 60)
    for a in modes:
        total[a]["loss_vs_full"] = sum(row[a]["score"] < row["full"]["score"] for row in rows)
        total[a]["gain_vs_full"] = sum(row[a]["score"] > row["full"]["score"] for row in rows)
    meta = dict(panel=panel, ids=ids, contexts=contexts, items=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                hashes={"synthesis": dict(code=digest, code_bytes=len(blob), assets=hashlib.sha256(asset).hexdigest(), asset_bytes=len(asset))}, reference="control = same latent codes without learned synthesis branch",
                report=report, informative=informative, passed=passed, gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, transformers=transformers.__version__, seconds=time.monotonic()-start)
    print(total, "advance", passed, flush=True)
    (OUT / "summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
