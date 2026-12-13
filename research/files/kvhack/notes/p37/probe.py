"""P37 encoder-only screen, with no question or answer available to the selector."""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness, items, REV, validate
from notes.p30.probe import Done
from notes.p33.probe import outputs, visible
from notes.p37.episodes import boundaries, cover, misses


def errors(k, v, q, variants):
    n = k.shape[1]
    times = torch.arange(n-32, n, device=k.device)
    logits, target = outputs(q, k, v, times)
    far = torch.arange(n, device=k.device)[None, :]
    remote = (far >= 4) & (far <= times.repeat_interleave(q.shape[0]//k.shape[0])[:, None]-512)
    recall = (logits.softmax(-1) * remote).sum(-1) >= .1
    loss = torch.stack([(target-visible(logits, v, mask)).square().sum(-1) for mask in variants])
    return torch.stack([loss.sum((1, 2)), (loss*recall).sum((1, 2))]), recall.sum()


class Probe:
    query_window = 32

    def __init__(self, codec):
        self.codec = codec
        self.edges = None

    def observe_prefill(self, l, h, q, k, v):
        self.codec.observe_prefill(l, h, q, k, v)
        if l == 12:
            self.edges = boundaries(h)

    def compress(self, kv, queries, info):
        n = info["context_length"]
        scores = self.codec._scores(kv)
        self.codec.seen.clear()
        self.result = {}
        for rate in (.055, .11):
            self.codec.keep = rate
            keep = F.pad(self.codec._select(scores, 4, n-4, 128), (4, 0), value=True)
            arms = [keep, *(cover(scores, keep, e) for e in self.edges)]
            gaps = {}
            for i, name in enumerate(("grid", "semantic"), 1):
                candidate = arms[i]
                assert candidate[..., :4].all() and candidate[..., -128:].all()
                assert torch.equal(keep.sum(-1), candidate.sum(-1))
                edge = self.edges[i-1]
                baseline, size = misses(keep, edge)
                left, size2 = misses(candidate, edge)
                assert size == size2 and left == 0
                gaps[name] = dict(pre=baseline, post=left, total=size, swaps=int((candidate & ~keep).sum()))
            measures = [errors(k[0], v[0], queries[l][0], [a[l] for a in arms])
                        for l, (k, v) in enumerate(kv)]
            values = torch.stack([m[0] for m in measures]).double().sum(0)
            assert torch.isfinite(values).all()
            self.result[rate] = dict(sse=values[0].tolist(), far=values[1].tolist(), gaps=gaps,
                                     recall_queries=int(torch.stack([m[1] for m in measures]).sum()))
        raise Done


def evaluate(docs):
    report = {}
    for rate in (.055, .11):
        rows = [d["values"][rate] for d in docs.values()]
        for i, name in enumerate(("grid", "semantic"), 1):
            def gain(key):
                base = sum(r[key][0] for r in rows)
                return 1 - sum(r[key][i] for r in rows)/base if base else None
            informative = [r for r in rows if r["recall_queries"] > 0 and r["far"][0] > 0]
            wins = sum(r["far"][i] < r["far"][0] for r in informative)
            removed = sum(r["gaps"][name]["pre"]-r["gaps"][name]["post"] for r in rows)
            all_gain, far_gain = gain("sse"), gain("far")
            passed = (all_gain is not None and all_gain >= -.05 and removed > 0 and wins >= 3
                      and far_gain is not None and far_gain > 0)
            report[f"{rate}-{name}"] = dict(sse=all_gain, far=far_gain, wins=wins,
                                            informative=len(informative), documents=len(rows),
                                            fewer_gaps=removed, passed=passed)
    return report


@torch.no_grad()
def main():
    assert harness.PROTOCOL == "agnostic:mask=normal"
    validate(Path("control"), Path("../out"))
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(
        harness.MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="kvh",
        device_map="cuda", local_files_only=True).eval()
    enc = Probe(harness.load_solution("control/compress.py", model, tok))
    docs = {}
    for shard, it in items("primary"):
        if shard in docs:
            continue
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        try:
            harness.run_item(model, tok, enc, None, it)
            raise AssertionError("unexpected decode")
        except Done:
            harness.check_hooks(model)
        torch.cuda.synchronize()
        docs[shard] = dict(values=enc.result, seconds=time.monotonic()-start,
                           peak=torch.cuda.max_memory_allocated()/2**30, item=harness.item_identity(it))
        print(shard, docs[shard], flush=True)
    assert len(docs) == 5
    result = dict(gpu=torch.cuda.get_device_name(), docs=docs, report=evaluate(docs),
                  worst=max(d["seconds"] for d in docs.values()), peak=max(d["peak"] for d in docs.values()))
    print(result["report"], result["worst"], result["peak"], flush=True)
    Path("../out/probe.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
