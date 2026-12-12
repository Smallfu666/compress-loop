"""One public prefill, two complete saved archives, two fresh decoders, one generation.

The candidate generation runs only after all control and candidate cache bytes match.
Run from kvhack/ with the team's offline environment, packs named control and longer.
"""
import io
import json
import os
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import harness
from tools import bench2

REV = "b968826d9c46dd6066d109eabc6255188de91218"


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


class Pair:
    query_window = 1

    def __init__(self, model, tok):
        self.enc, self.dec = [
            [harness.load_solution(f"{pack}/compress.py", model, tok) for pack in ("control", "longer")]
            for _ in range(2)
        ]

    def observe_prefill(self, *args):
        self.enc[0].observe_prefill(*args)

    def compress(self, kv, queries, info):
        self.enc[1].seen = self.enc[0].seen.copy()
        self.times = []
        for i, codec in enumerate(self.enc):
            start = now()
            archive = codec.compress(kv, queries, info)
            buffer = io.BytesIO()
            torch.save(archive, buffer)
            self.times.append(now() - start)
            if i == 0:
                self.base = buffer.getvalue()
            else:
                self.size = buffer.tell()
                return archive

    def decompress(self, candidate):
        start = now()
        control = self.dec[0].decompress(torch.load(io.BytesIO(self.base), weights_only=True))
        self.times[0] += now() - start
        start = now()
        result = self.dec[1].decompress(candidate)
        self.times[1] += now() - start
        assert len(control) == len(result) == 36
        for a, b in zip(control, result):
            assert len(a) == len(b) == 3
            for x, y in zip(a, b):
                assert x.dtype == y.dtype and x.shape == y.shape
                assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
        return result


def main():
    assert harness.PROTOCOL == "agnostic:mask=normal"
    todo = []
    for n in (16384, 4096, 8192):
        items = harness.load_items([n], 2, "kvh", 2)
        todo.extend((f"r{n // 1024}", items[i]) for i in (1, 17))
    for name, file, indices in [("mrcr", "mrcr/mrcr-dev.jsonl", [2, 18]),
                                ("lb", "bench2/bench2-dev.jsonl", [3, 15])]:
        items = bench2.load_items(Path(os.environ["SB_DATA2"]) / file, "dev")
        bench2.attach_hashes(items)
        todo.extend((name, items[i]) for i in indices)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV)
    model = harness.AutoModelForCausalLM.from_pretrained(
        harness.MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda", attn_implementation="kvh").eval()
    assert (getattr(model.config, "_commit_hash", None) or REV) == REV
    pair = Pair(model, tok)
    harness.check_hooks(model)
    with open("../out/pairs.jsonl", "x") as out:
        for shard, item in todo:
            r = harness.run_item(model, tok, pair, pair, item)
            harness.check_hooks(model)
            assert pair.size == r["nbytes"] and r["orig"] == r["n"] * 147456
            r.update(item_hash=harness.item_identity(item), shard=shard, control_bytes=len(pair.base),
                     codec_seconds=pair.times, exact=True, protocol=f"{harness.PROTOCOL}:model={harness.MODEL}@{REV}")
            print(json.dumps(r), file=out, flush=True)
            print(shard, r["n"], r["control_bytes"], r["nbytes"], pair.times, flush=True)


if __name__ == "__main__":
    main()
