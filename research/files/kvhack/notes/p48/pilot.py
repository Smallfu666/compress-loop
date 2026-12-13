"""Matched BF16 test of independent quoted probes versus positive excess over neutral."""
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p40.screen import harness, REV, panel
from notes.p48.quotes import retrieve


class Quotes:
    query_window = 1

    def __init__(self, model=None, tok=None, contrast=False):
        self.model, self.tok, self.contrast = model, tok, contrast

    def compress(self, kv, queries, info):
        s = retrieve(self.model, self.tok, info["input_ids"], kv, self.contrast)[:, :, 4:].contiguous()
        s[:, :, -16:] = torch.inf
        mask = torch.zeros(s.numel(), device=s.device, dtype=torch.bool)
        mask[s.flatten().argsort(descending=True)[:round(.06 * s.numel())]] = True
        mask = torch.nn.functional.pad(mask.view_as(s), (4, 0), value=True)
        assert mask[:, :, -16:].all()
        rows = [torch.stack([k[0][m], v[0][m]]) for (k, v), m in zip(kv, mask)]
        return torch.cat(rows, dim=1), mask.sum(-1).int()

    def decompress(self, wire):
        rows, counts = wire
        layers = []
        at = 0
        for lengths in counts.tolist():
            data = rows.new_zeros(2, len(lengths), max(lengths), rows.size(-1))
            visible = torch.arange(max(lengths), device=rows.device)[None] < counts[len(layers), :, None]
            end = at + sum(lengths)
            data[:, visible] = rows[:, at:end]
            layers.append((data[:1], data[1:], visible[None]))
            at = end
        assert at == rows.size(1)
        return layers


def main():
    start = time.monotonic()
    assert harness.PROTOCOL == "agnostic:mask=normal"
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    todo = panel(tok)[:6]
    assert len(todo) == 6
    print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(), len(todo), flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(
        harness.MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="kvh",
        device_map="cuda", local_files_only=True).eval()
    assert (getattr(model.config, "_commit_hash", None) or REV) == REV
    versions = [p._version for p in model.parameters()]
    arms = {"full": tuple(harness.load_solution("kvhack/solutions/identity.py", None, None) for _ in range(2)),
            "direct": (Quotes(model, tok), Quotes()), "contrast": (Quotes(model, tok, True), Quotes())}
    groups = []
    with Path("out/pairs.jsonl").open("x") as f:
        for it, n in todo:
            group = {}
            for name, (encoder, decoder) in arms.items():
                torch.cuda.reset_peak_memory_stats()
                r = harness.run_item(model, tok, encoder, decoder, it)
                harness.check_hooks(model)
                assert [p._version for p in model.parameters()] == versions and r["orig"] == 147456*n
                r.update(item_hash=harness.item_identity(it), peak=torch.cuda.max_memory_allocated()/2**30)
                group[name] = r
            for key in ("kept_frac", "nbytes", "item_hash"):
                assert group["direct"][key] == group["contrast"][key]
            groups.append(group)
            print(json.dumps(group, allow_nan=False), file=f, flush=True)
            print(n, [r["score"] for r in group.values()], flush=True)
    report = {}
    for name in arms:
        records = [g[name] for g in groups]
        score = math.fsum(r["score"] for r in records)
        report[name] = dict(score=score, count=len(records), peak=max(r["peak"] for r in records),
                            worst=max(r["t_total"] for r in records),
                            ratio=sum(r["orig"] for r in records)/sum(r["nbytes"] for r in records))
    denom = report["full"]["score"]
    for a, r in report.items():
        r["P"] = 100*r["score"]/denom if denom else None
        r["losses"] = sum(g[a]["score"] < g["full"]["score"] for g in groups)
    digest = hashlib.sha256("\n".join(g["full"]["item_hash"] for g in groups).encode()).hexdigest()
    summary = dict(report=report, items=digest, gpu=torch.cuda.get_device_name(), seconds=time.monotonic()-start)
    Path("out/summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
