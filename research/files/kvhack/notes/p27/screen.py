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
    assert digest == "655962620f272b310ce6ad543bd9e1fdbdaef6a3e4647c33faeb0554f748563f"
    arms = ("initial", "distill")
    source = "kvhack/solutions/v27.py"
    from solutions import v27

    class Writer(v27.KVCompressor):
        def __init__(self, name):
            super().__init__(model, tok)
            self.name = name

        def compress(self, kv, queries, info):
            wire, self.losses = v27.distill(self.model, kv, info["input_ids"], 3 if self.name == "distill" else 0)
            return wire

    model_versions = [p._version for p in model.parameters()]
    enc = {arm: Writer(arm) for arm in arms}
    dec = {arm: harness.load_solution(source, None, None) for arm in arms}
    harness.check_hooks(model)
    with open("out/v27.jsonl", "x") as out:
        for item in items:
            for arm in arms:
                torch.cuda.reset_peak_memory_stats()
                row = harness.run_item(model, tok, enc[arm], dec[arm], item)
                harness.check_hooks(model)
                assert [p._version for p in model.parameters()] == model_versions
                assert all(p.grad is None for p in model.parameters())
                assert row["orig"] == 147456 * row["n"]
                assert row["kept_frac"] == v27.capacity(row["n"]) / row["n"]
                row.update(arm=arm, losses=enc[arm].losses, item_hash=harness.item_identity(item),
                           protocol=f"{harness.PROTOCOL}:model={harness.MODEL}@{REV}",
                           peak_gb=torch.cuda.max_memory_allocated()/2**30, ratio=row["orig"]/row["nbytes"])
                print(json.dumps(row), file=out, flush=True)
                print(arm, row["id"], row["n"], row["score"], row["ratio"], row["t_total"], flush=True)


if __name__ == "__main__":
    main()
