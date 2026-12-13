"""Public, question-agnostic whole-span selection test. All metrics are computed in the GPU job."""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import harness
from notes.p29.screen import REV
from notes.p36.transfer import actual_length

FIRST, LAST, STEP = 64, 128, 32


def surprises(model, ids, blocks):
    # This extra forward scores the original prefix only. No question or generated completion enters it.
    h = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state[0]
    end = FIRST + blocks*STEP
    costs = []
    for start in range(FIRST, end, 256):
        stop = min(start+256, end)
        logits = model.lm_head(h[start-1:stop-1]).float()
        costs.append(F.cross_entropy(logits, ids[0, start:stop], reduction="none"))
        del logits
    per_block = torch.cat(costs).reshape(blocks, STEP)
    assert per_block.isfinite().all()
    return per_block.topk(4, dim=-1).values.sum(-1)


def positions(model, ids):
    n = ids.shape[-1]
    device = ids.device
    blocks = (n-FIRST-LAST)//STEP
    assert blocks > 0
    slots = max(1, round(.30*blocks))
    if model is None:
        order = torch.arange(slots, device=device)
        chosen = (2*order+1)*blocks//(2*slots)
    else:
        score = surprises(model, ids, blocks)
        chosen = score.argsort(descending=True, stable=True)[:slots].sort().values
    spans = FIRST + chosen[:, None]*STEP + torch.arange(STEP, device=device)[None, :]
    pos = torch.cat((torch.arange(FIRST, device=device), spans.flatten(),
                     torch.arange(FIRST+blocks*STEP, n, device=device)))
    assert pos.numel() == n-(blocks-slots)*STEP
    assert (pos[1:] > pos[:-1]).all() and int(pos[0]) == 0 and int(pos[-1]) == n-1
    return pos


class ContextSpans:
    query_window = 1

    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def compress(self, kv, queries, info):
        ix = positions(self.model, info["input_ids"])
        # Copy already-rotated original keys and their matching values. The decoder consumes no index table.
        return [(k.index_select(2, ix), v.index_select(2, ix)) for k, v in kv]


def panel(tok):
    todo = []
    seen = set()
    for n in (4096, 8192, 16384):
        old = harness.load_items([n], 2, "kvh", 2)
        seen.update(harness.item_identity(i) for i in old)
        rows = harness.load_items([n], 2, "kvh", 10)
        assert len(old) == len(rows) == 26
        for i in (7, 9, 11, 13, 15, 17, 23, 25):
            row = rows[i]
            actual = actual_length(tok, row)
            if not 4096 <= actual <= 16384:
                continue
            key = harness.item_identity(row)
            assert key not in seen
            seen.add(key)
            todo.append((row, actual))
    assert todo
    return todo


def summarize(groups):
    report = {}
    for arm in ("full", "uniform", "surprise"):
        rows = [g[arm] for g in groups]
        score = math.fsum(r["score"] for r in rows)
        raw = sum(r["orig"] for r in rows)
        wire = sum(r["nbytes"] for r in rows)
        report[arm] = dict(count=len(rows), score=score, raw=raw, wire=wire, ratio=raw/wire,
                           peak=max(r["peak"] for r in rows), worst=max(r["t_total"] for r in rows),
                           worst_compress=max(r["t_compress"] for r in rows),
                           lost=sum(g[arm]["score"] < g["full"]["score"] for g in groups),
                           gained=sum(g[arm]["score"] > g["full"]["score"] for g in groups))
    ref = report["full"]["score"]
    for r in report.values():
        r["P"] = 100*r["score"]/ref if ref else None
    return report


def main():
    start = time.monotonic()
    assert harness.PROTOCOL == "agnostic:mask=normal"
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    todo = panel(tok)
    print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(), len(todo), flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(
        harness.MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="kvh",
        device_map="cuda", local_files_only=True).eval()
    assert (getattr(model.config, "_commit_hash", None) or REV) == REV
    versions = [p._version for p in model.parameters()]
    full = harness.load_solution("kvhack/solutions/identity.py", None, None)
    decoder = harness.load_solution("kvhack/solutions/identity.py", None, None)
    arms = {"full": full, "uniform": ContextSpans(None), "surprise": ContextSpans(model)}
    groups = []
    with Path("out/pairs.jsonl").open("x") as f:
        for it, n in todo:
            group = {}
            for name, enc in arms.items():
                torch.cuda.reset_peak_memory_stats()
                r = harness.run_item(model, tok, enc, decoder, it)
                harness.check_hooks(model)
                assert [p._version for p in model.parameters()] == versions
                assert r["orig"] == 147456*n and r["n"] == n and r["nbytes"] > 0
                r.update(item_hash=harness.item_identity(it), peak=torch.cuda.max_memory_allocated()/2**30)
                group[name] = r
            for k in ("id", "item_hash", "orig", "answer"):
                assert all(r[k] == group["full"][k] for r in group.values())
            assert group["uniform"]["kept_frac"] == group["surprise"]["kept_frac"]
            assert group["uniform"]["nbytes"] == group["surprise"]["nbytes"]
            groups.append(group)
            print(json.dumps(group, allow_nan=False), file=f, flush=True)
            print(it["id"], n, [r["score"] for r in group.values()], flush=True)
    report = summarize(groups)
    v = report["surprise"]
    passed = (v["P"] is not None and v["P"] >= 95 and v["score"] > report["uniform"]["score"]
              and v["ratio"] >= 2.5 and v["lost"] <= 1 and v["peak"] <= 29 and v["worst"] < 60)
    digest = hashlib.sha256("\n".join(g["full"]["item_hash"] for g in groups).encode()).hexdigest()
    result = dict(gpu=torch.cuda.get_device_name(), items=digest, report=report,
                  elapsed=time.monotonic()-start, passed=passed)
    Path("out/summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
