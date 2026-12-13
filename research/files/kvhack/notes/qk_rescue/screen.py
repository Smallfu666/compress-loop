"""Issue 92. Small paired dev comparison, preserving the original harness."""
from pathlib import Path
import json
import os
import sys
import tempfile

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import harness
from tools import bench2, pack_v10
from tools.fit_basis import MREV


def main():
    assert harness.PROTOCOL == "agnostic:mask=normal"
    print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(), MREV)
    root = Path(os.environ["SB_DATA2"])
    store = Path(os.environ["KVH_STORE"])
    # Alternate development items from the two length bands and all needle counts.
    mr = bench2.load_items(root / "mrcr/mrcr-dev.jsonl", "dev")
    lb = bench2.load_items(root / "bench2/bench2-dev.jsonl", "dev")
    assert (len(mr), len(lb)) == (24, 39)
    ruler = harness.load_items([4096], 1, "kvh", 2)
    assert len(ruler) == 13
    sets = {"r4": ruler, "lb": lb[1::13], "mrcr": [mr[i] for i in (1, 13, 17)]}
    configs = {"p20": (.20, 1.6, 1.5), "p16": (.16, 1.6, 1.5), "f_p16": (.16, 1.4, 1.3)}
    if Path("out/qk.pt").is_file():
        configs["qkf_p16"] = configs["f_p16"]
    only = "--only-qk" in sys.argv
    if only:
        configs = {"qkf_p16": configs["qkf_p16"]}
    with tempfile.TemporaryDirectory(dir=".") as temp:
        paths = {} if only else {"identity": "kvhack/solutions/identity.py"}
        for name, (keep, k, v) in configs.items():
            dst = Path(temp) / name
            qk = ["--qk", "out/qk.pt"] if name == "qkf_p16" else []
            pack_v10.main(["--klt", str(store / "klt_v1.pt"), "--kvzap", str(store / "assets_kvzap.pt"),
                           "--unit", "head", "--fit", "all", "--out-dir", str(dst), *qk,
                           f"KVH_KEEP={keep}", f"KVH_STEP_K={k}", f"KVH_STEP_V={v}", f"KVH_QK={int(bool(qk))}"])
            paths[name] = str(dst / "compress.py")
        tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=MREV, local_files_only=True)
        model = harness.AutoModelForCausalLM.from_pretrained(
            harness.MODEL, revision=MREV, dtype=torch.bfloat16, device_map="cuda",
            attn_implementation="kvh", local_files_only=True).eval()
        arms = {name: (harness.load_solution(path, model, tok), harness.load_solution(path, model, tok))
                for name, path in paths.items()}
        harness.check_hooks(model)
        with open("out/paired.jsonl", "x") as stream:
            for shard, items in sets.items():
                for item in items:
                    rows = {}
                    for name, (enc, dec) in arms.items():
                        row = harness.run_item(model, tok, enc, dec, item)
                        assert row["id"] == item["id"] and min(row["orig"], row["nbytes"]) > 0
                        if shard != "r4":
                            row.update(bench2.score_row(row["pred"], item["answer"]))
                        rows[name] = row
                        harness.check_hooks(model)
                    assert len({r["orig"] for r in rows.values()}) == 1
                    if "qkf_p16" in rows and not only:
                        assert rows["qkf_p16"]["nbytes"] == rows["f_p16"]["nbytes"]
                    print(json.dumps(dict(shard=shard, item_hash=harness.item_identity(item), revision=MREV,
                                          protocol=harness.PROTOCOL, arms=rows)), file=stream, flush=True)
                    print(shard, item["id"], {n: r["score"] for n, r in rows.items()}, flush=True)


if __name__ == "__main__":
    main()
