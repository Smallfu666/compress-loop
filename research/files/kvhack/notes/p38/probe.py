"""Compare the exact expansion rule with an equivalent log-mass calculation on GPU."""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness, items, REV, validate
from notes.p30.probe import Done
from notes.p33.probe import outputs
from notes.p38.sample import partition, sample

SEEDS = (121, 347, 593)
MODES = ("time", "score")
WEIGHTS = ("unit", "cap8", "exact")
RATES = (.055, .11)


def fixture():
    gen = torch.Generator(device="cuda").manual_seed(97)
    logits = torch.randn((8, 12), device="cuda", dtype=torch.float64, generator=gen)
    values = torch.randn((12, 16), device="cuda", dtype=torch.float64, generator=gen)
    counts = torch.tensor([1, 2, 0, 3, 0, 0, 4, 1, 0, 0, 0, 1], device="cuda")
    rows = torch.arange(12, device="cuda").repeat_interleave(counts)
    literal = logits[:, rows].softmax(-1) @ values[rows]
    log_mass = (logits + counts.double().log()).softmax(-1) @ values
    error = float((literal-log_mass).abs().max())
    assert error < 1e-10
    return error


def layer_stats(k, v, q, keep, scores, generators):
    n = k.shape[1]
    t = torch.arange(n-32, n, device=k.device)
    logits, y = outputs(q, k, v, t)
    teacher = logits.logsumexp(-1)

    def stats(counts):
        weighted = logits + counts.float().log()[:, None, :]
        estimate = weighted.softmax(-1) @ v.float()
        return torch.stack([(estimate-y).square().sum(), (weighted.logsumexp(-1)-teacher).abs().sum()])

    measurements = [stats(keep)]
    for mode in MODES:
        parts = partition(scores, keep, mode == "score")
        for seed in SEEDS:
            count = sample(parts, generators[mode, seed])
            assert torch.equal((count > 0).sum(-1), keep.sum(-1))
            assert (count[:, :4] == 1).all() and (count[:, -128:] == 1).all()
            totals = count.sum(-1)
            assert (totals <= n).all() and (count >= 0).all()
            assert ((totals == n) | (keep[:, 4:-128].sum(-1) < 4)).all()
            for weight in (count > 0, count.clamp_max(8), count):
                measurements.append(stats(weight))
    return torch.stack(measurements)


def keys():
    return ["plain"] + [f"{m}/{s}/{w}" for m in MODES for s in SEEDS for w in WEIGHTS]


class Probe:
    query_window = 32

    def __init__(self, codec):
        self.codec = codec
        self.observe_prefill = codec.observe_prefill

    def compress(self, kv, queries, info):
        n = info["context_length"]
        scores = self.codec._scores(kv)
        self.codec.seen.clear()
        self.result = {}
        for rate in RATES:
            self.codec.keep = rate
            keep = F.pad(self.codec._select(scores, 4, n-4, 128), (4, 0), value=True)
            gens = {(m, s): torch.Generator(device=scores.device).manual_seed(s) for m in MODES for s in SEEDS}
            total = torch.stack([layer_stats(k[0], v[0], queries[l][0], keep[l], scores[l], gens)
                                 for l, (k, v) in enumerate(kv)]).double().sum(0)
            assert torch.isfinite(total).all()
            self.result[rate] = dict(zip(keys(), total.tolist(), strict=True))
        raise Done


def report(docs):
    results = {}
    for rate in RATES:
        for mode in MODES:
            for weight in WEIGHTS[1:]:
                trials = []
                for seed in SEEDS:
                    arm = f"{mode}/{seed}/{weight}"
                    unit = f"{mode}/{seed}/unit"
                    entries = [d["values"][rate] for d in docs.values()]
                    def gain(j):
                        return 1 - sum(r[arm][j] for r in entries) / sum(r["plain"][j] for r in entries)
                    wins = sum(r[arm][0] < min(r["plain"][0], r[unit][0]) for r in entries)
                    trials.append(dict(seed=seed, wins=wins, sse_gain=gain(0), partition_gain=gain(1)))
                passed = all(t["wins"] >= 4 and t["sse_gain"] >= .05 and t["partition_gain"] > 0 for t in trials)
                results[f"{rate}/{mode}/{weight}"] = dict(trials=trials, passed=passed)
    return results


@torch.no_grad()
def main():
    assert harness.PROTOCOL == "agnostic:mask=normal"
    out = Path("../out")
    validate(Path("control"), out)
    fixture_error = fixture()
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
        print(shard, docs[shard]["seconds"], flush=True)
    assert len(docs) == 5
    result = dict(gpu=torch.cuda.get_device_name(), docs=docs, report=report(docs), fixture_error=fixture_error,
                  worst=max(d["seconds"] for d in docs.values()), peak=max(d["peak"] for d in docs.values()))
    for k, r in result["report"].items():
        print(k, r)
    (out/"probe.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
