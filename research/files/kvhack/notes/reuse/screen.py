"""Issue 94. Run from the repo root in an allocation with the existing offline caches."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import harness
from tools import bench2, pack_v10

REV = "b968826d9c46dd6066d109eabc6255188de91218"
ARMS = {"control": 0, "tight": 1.35, "wide": 2.0}


def datasets(screen):
    if screen == "ruler":
        rows = harness.load_items([16384], 1, "kvh", 2)
        assert len(rows) == len(harness.TASKS)
        return {"r16": rows}
    if screen != "mixed":
        raise ValueError(screen)
    base = Path(os.environ["SB_DATA2"])
    mrcr = bench2.load_items(base / "mrcr/mrcr-dev.jsonl", "dev")
    lb = bench2.load_items(base / "bench2/bench2-dev.jsonl", "dev")
    assert len(mrcr) == 24 and len(lb) == 39
    return {"mrcr": mrcr[::4], "lb": lb[::6]}


def pack(dst, screen):
    store = Path(os.environ["KVH_STORE"])
    args = ["--klt", str(store / "klt_v1.pt"), "--kvzap", str(store / "assets_kvzap.pt"),
            "--unit", "head", "--fit", "all"]
    flags = ["KVH_KEEP=0.2", "KVH_STEP_K=1.6", "KVH_STEP_V=1.5", "KVH_TAIL=128", "KVH_TAILSTEP=0.5",
             "KVH_SCORE=kvzap"]
    if screen == "mixed":
        args += ["--pred", os.environ["KVH_C28_WEIGHTS"], "--pred-previous-layer",
                 "--ctx-temporal-from", os.environ["KVH_C29_TEMPORAL"]]
        flags += ["KVH_PRED=ctx", "KVH_CTX_BUCKETS=16", "KVH_CTX_PASSES=3", "KVH_SIDE=1", "KVH_PACK2=1"]
    paths = {"identity": "kvhack/solutions/identity.py"}
    hashes = set()
    for name, factor in ARMS.items():
        path = dst / name
        pack_v10.main([*args, "--out-dir", str(path), *flags, f"KVH_REUSE={factor}"])
        asset = path / "assets.pt"
        assert asset.stat().st_size <= 100 * 1024**2
        assert (path / "compress.py").stat().st_size <= 1024**2
        hashes.add(hashlib.sha256(asset.read_bytes()).hexdigest())
        paths[name] = str(path / "compress.py")
    assert len(hashes) == 1
    return paths


def summarize(pairs):
    def total(arm, key):
        return sum(pair[arm][key] for pair in pairs)

    for name in pairs[0]:
        scores = {}
        for field in ("score", "difflib"):
            if field in pairs[0][name]:
                base = total("identity", field)
                scores[field] = round(100 * total(name, field) / base, 3) if base else None
        print(name, len(pairs), scores, "ratio", round(total(name, "orig") / total(name, "nbytes"), 3),
              "max_s", round(max(p[name]["t_total"] for p in pairs), 3),
              "losses", sum(p[name]["score"] < p["control"]["score"] for p in pairs), flush=True)


def main(screen):
    assert harness.PROTOCOL == "agnostic:mask=normal"
    print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(), flush=True)
    shards = datasets(screen)
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        paths = pack(Path(tmp), screen)
        tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
        model = harness.AutoModelForCausalLM.from_pretrained(
            harness.MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda",
            attn_implementation="kvh", local_files_only=True).eval()
        arms = {k: (harness.load_solution(v, model, tok), harness.load_solution(v, model, tok))
                for k, v in paths.items()}
        harness.check_hooks(model)
        with open("out/paired.jsonl", "x") as out:
            for shard, items in shards.items():
                pairs = []
                for item in items:
                    pair = {}
                    for name, (enc, dec) in arms.items():
                        row = harness.run_item(model, tok, enc, dec, item)
                        harness.check_hooks(model)
                        assert row["id"] == item["id"] and min(row["nbytes"], row["orig"]) > 0
                        if shard in ("lb", "mrcr"):
                            row.update(bench2.score_row(row["pred"], item["answer"]))
                        pair[name] = row
                    assert len({r["orig"] for r in pair.values()}) == 1
                    assert len({pair[name]["kept_frac"] for name in ARMS}) == 1
                    pairs.append(pair)
                    print(json.dumps(dict(shard=shard, item_hash=harness.item_identity(item),
                                          protocol=harness.PROTOCOL, revision=REV, arms=pair)),
                          file=out, flush=True)
                    print(shard, len(pairs), [round(r["orig"] / r["nbytes"], 2) for r in pair.values()], flush=True)
                summarize(pairs)


if __name__ == "__main__":
    main(sys.argv[1])
