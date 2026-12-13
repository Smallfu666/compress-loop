"""Small, predeclared public RULER screen. Execute from the repository root."""
import hashlib
import json
from pathlib import Path
import sys

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import harness

REV = "b968826d9c46dd6066d109eabc6255188de91218"
PICKS = (0, 8, 14, 22)


def main():
    assert harness.PROTOCOL == "agnostic:mask=normal"
    print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(), flush=True)
    items = []
    for length in (4096, 8192, 16384):
        rows = harness.load_items([length], 2, "kvh", 2)
        assert len(rows) == 26
        items.extend(rows[i] for i in PICKS)
    digest = hashlib.sha256("\n".join(harness.item_identity(r) for r in items).encode()).hexdigest()
    print("public set", digest, flush=True)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(
        harness.MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="kvh", local_files_only=True).eval()
    assert (getattr(model.config, "_commit_hash", None) or REV) == REV
    source = "kvhack/solutions/v24.py"
    enc = harness.load_solution(source, model, tok)
    dec = harness.load_solution(source, None, None)
    harness.check_hooks(model)
    with open("out/v24.jsonl", "x") as out:
        for item in items:
            torch.cuda.reset_peak_memory_stats()
            row = harness.run_item(model, tok, enc, dec, item)
            harness.check_hooks(model)
            assert row["kept_frac"] == 1. and row["orig"] == 147456*row["n"]
            row.update(item_hash=harness.item_identity(item), protocol=f"{harness.PROTOCOL}:model={harness.MODEL}@{REV}",
                       peak_gb=torch.cuda.max_memory_allocated()/2**30, ratio=row["orig"]/row["nbytes"])
            print(json.dumps(row), file=out, flush=True)
            print(row["id"], row["n"], row["score"], row["ratio"], row["t_total"], flush=True)


if __name__ == "__main__":
    main()
