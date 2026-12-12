"""P08: run one packed solution on a fixed, pre-registered set of public items and write one scored row per item.

Run from kvhack/ inside a GPU allocation with the offline caches:
    python -u notes/p08/run.py SOLUTION OUT.jsonl --sets mrcr,mval,r8,lb [--data2 DIR]
A set may be limited to its first k selected items with name:k. Every row is flushed as soon as it is scored;
any error ends the process with a non-zero code.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import harness  # noqa: E402
from tools import bench2  # noqa: E402

REV = "b968826d9c46dd6066d109eabc6255188de91218"
# Fixed before any run. None of these items was used in #94 (RULER 16k offset 2, MRCR dev [::4], LongBench dev [::6]).
SETS = {
    "mrcr": ("mrcr/mrcr-dev.jsonl", "dev", slice(2, None, 4)),
    "mval": ("mrcr/mrcr-validation.jsonl", "validation", slice(0, None, 4)),
    "lb": ("bench2/bench2-dev.jsonl", "dev", slice(3, None, 6)),
    "r8": (8192, None, slice(3, None, 4)),
}


def items(name, data2):
    src, split, pick = SETS[name]
    if isinstance(src, int):
        rows = harness.load_items([src], 2, "kvh", 2)
        assert len(rows) == 2 * len(harness.TASKS)
    else:
        rows = bench2.load_items(Path(data2) / src, split)
        bench2.attach_hashes(rows)
    return rows[pick]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solution")
    ap.add_argument("out")
    ap.add_argument("--sets", required=True)
    ap.add_argument("--data2", default=os.environ.get("SB_DATA2", f"/work/{os.environ.get('USER')}/kvh/bench2data"))
    a = ap.parse_args()
    assert harness.PROTOCOL == "agnostic:mask=normal", harness.PROTOCOL
    todo = []
    for spec in a.sets.split(","):
        name, _, k = spec.partition(":")
        chosen = items(name, a.data2)
        todo += [(name, it) for it in (chosen[:int(k)] if k else chosen)]
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, dtype=torch.bfloat16,
                                                         device_map="cuda", attn_implementation="kvh").eval()
    revision = getattr(model.config, "_commit_hash", None) or REV
    assert revision == REV, revision
    protocol = f"{harness.PROTOCOL}:model={harness.MODEL}@{revision}"
    comp_c = harness.load_solution(a.solution, model, tok)
    comp_d = harness.load_solution(a.solution, model, tok)
    harness.check_hooks(model)
    with open(a.out, "x", encoding="utf-8") as f:
        for shard, it in todo:
            torch.cuda.reset_peak_memory_stats()
            r = harness.run_item(model, tok, comp_c, comp_d, it)
            harness.check_hooks(model)
            assert r["id"] == it["id"] and min(r["nbytes"], r["orig"]) > 0
            r.update(shard=shard, item_hash=harness.item_identity(it), protocol=protocol, revision=revision,
                     peak_gb=torch.cuda.max_memory_allocated() / 2**30, ratio=r["orig"] / r["nbytes"])
            if shard != "r8":
                r.update(bench2.score_row(r["pred"], it["answer"]))
                r["mrcr"] = bench2.mrcr_score(r["pred"], it["answer"], it.get("random_string_to_prepend", ""))
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(shard, r["id"], f"n={r['n']} ratio={r['ratio']:.2f} score={r['score']:.2f} t={r['t_total']:.1f}s",
                  flush=True)


if __name__ == "__main__":
    main()
