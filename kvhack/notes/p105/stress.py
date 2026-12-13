"""Run the exact frozen codecs on non-benchmark contexts and decode in reverse order."""
import io
import json
from pathlib import Path
import random
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p82.boundary import fingerprint, prefill, wikitext_segments
from notes.p101.replay import ROOT, OUT, REV, complete, files, harness

CASES = ((4097, "prose"), (16384, "repeat"), (6144, "noise"), (8191, "repeat"),
         (6145, "prose"), (8193, "noise"), (4096, "repeat"), (12293, "prose"),
         (8192, "prose"), (6143, "repeat"), (16383, "noise"), (3651, "prose"),
         (11999, "noise"), (12000, "repeat"), (12001, "prose"), (4097, "prose"))
SOURCES = {
    "standard": ("p82-fit", "p82-audit", "9bf1a185f23ade56b84573e3a236b0bf49a7751dc21837cfe19596912404fe79"),
    "high": ("p82-rate", "p82-raudit", "710db9f1eb34afd899dde3d4920514709ea8e1d51bf34cd900487a5dff472832"),
    "vector": ("p101-fit", "p101-audit", "c8e56c8c68eb0c32e42e13a7d076e65eadcd09a16c57f5cb5c7cf2eff14f7733"),
}


def source(name):
    job, audit, sha = SOURCES[name]
    complete(ROOT / job / "out")
    complete(ROOT / audit / "out")
    meta = json.loads((ROOT / audit / "out/audit.json").read_text())
    assert meta["code"] == sha and meta["count"] == 96 and meta["check"]["independent"]
    path = ROOT / job / "kvhack/corrected"
    hashes = files(path, sha, meta["assets"])
    assert hashes == meta["check"]["hashes"]
    return str(path / "compress.py"), hashes


def sequence(tok, n, kind):
    if kind == "prose":
        ids = wikitext_segments(tok, 3, n)[-1]
    elif kind == "repeat":
        ids = tok(" words", add_special_tokens=False).input_ids[:1] * n
    else:
        ids = random.Random(17399 + n).choices(range(256, 40000), k=n)
    assert len(ids) == n
    return ids


def clean_record(i, arm):
    return Path(f"test-{arm}-{i}.pt")


def flush(report):
    (OUT / "probe.json").write_text(json.dumps(report, indent=2, allow_nan=False))


@torch.no_grad()
def encode():
    assert harness.PROTOCOL == "agnostic:mask=normal"
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL, revision=REV, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="kvh", device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    report = dict(gpu=torch.cuda.get_device_name(), cases=len(CASES), hashes={}, arms={}, complete=False)
    for name in SOURCES:
        path, hashes = source(name)
        report["hashes"][name] = hashes
        encoder = harness.load_solution(path, model, tok)
        decoder = harness.load_solution(path, None, None)
        assert encoder.query_window == 128 and not hasattr(encoder, "observe_prefill")
        records = report["arms"][name] = []
        for index, (n, kind) in enumerate(CASES):
            report["current"] = [name, index, n, kind, "write"]
            flush(report)
            seq = sequence(tok, n, kind)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            tick = time.monotonic()
            harness.ST.update(mode="prefill", W=encoder.query_window, queries={}, masks={}, observe=None)
            kv = prefill(model, seq)
            queries = [harness.ST["queries"][i] for i in range(36)]
            obj = encoder.compress(kv, queries, dict(input_ids=torch.tensor([seq], device="cuda"),
                                                      context_length=n, query_window=encoder.query_window))
            stream = clean_record(index, name)
            buf = io.BytesIO()
            torch.save(obj, buf)
            stream.write_bytes(buf.getvalue())
            del buf
            del kv, queries, obj
            decoded = decoder.decompress(torch.load(stream, weights_only=True))
            torch.cuda.synchronize()
            elapsed = time.monotonic() - tick
            peak = torch.cuda.max_memory_allocated() / 2**30
            wire = stream.stat().st_size
            value = fingerprint(decoded, n)
            del decoded
            harness.check_hooks(model)
            assert [p._version for p in model.parameters()] == versions
            assert elapsed < 60 and peak <= 29 and 0 < wire <= 2 * 147456 * n
            records.append(dict(n=n, kind=kind, wire=wire, elapsed=elapsed, peak=peak, decoded=value))
            print(name, index, n, kind, wire, flush=True)
            flush(report)
        assert records[0]["decoded"] == records[-1]["decoded"]
        assert records[0]["wire"] == records[-1]["wire"]
        del encoder, decoder


@torch.no_grad()
def decode():
    report = json.loads((OUT / "probe.json").read_text())
    report["summary"] = {}
    for name in reversed(SOURCES):
        path, hashes = source(name)
        assert report["hashes"][name] == hashes
        dec = harness.load_solution(path, None, None)
        records = report["arms"][name]
        assert len(records) == len(CASES)
        for index in reversed(range(len(records))):
            row = records[index]
            n, kind = CASES[index]
            report["current"] = [name, index, n, kind, "reload"]
            flush(report)
            stream = clean_record(index, name)
            assert (n, kind) == (row["n"], row["kind"]) and stream.stat().st_size == row["wire"]
            tick = time.monotonic()
            output = dec.decompress(torch.load(stream, weights_only=True))
            torch.cuda.synchronize()
            row["reload"] = time.monotonic() - tick
            assert row["reload"] < 60 and fingerprint(output, n) == row["decoded"]
            del output
            print("matched", name, index, flush=True)
        report["summary"][name] = dict(matched=len(records),
            max_seconds=max(r["elapsed"] for r in records), max_reload=max(r["reload"] for r in records),
            peak=max(r["peak"] for r in records),
            min_ratio=min(r["n"] * 147456 / r["wire"] for r in records))
        del dec
    del report["current"]
    report["complete"] = True
    flush(report)


if __name__ == "__main__":
    {"write": encode, "read": decode}[sys.argv[1]]()
