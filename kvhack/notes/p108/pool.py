"""Join by actual item fingerprints and calculate subset sensitivity without choosing a subset."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p108.bench import ROOT, OUT, REV, digest, complete, total, harness, actual_length
from notes.p104.diagnose import load_candidate, files, SRC, CODE, ASSET


def retrieval(tok, frozen):
    records = []
    for n in (4096, 16384):
        run = ROOT / f"p108-r{n}"
        complete(run / "out")
        meta = json.loads((run / "out/probe.json").read_text())
        assert meta["complete"] and meta["hashes"] == frozen
        rows = [json.loads(s) for s in (run / "kvhack/scores.jsonl").read_text().splitlines()]
        assert meta["all"] == total(rows)
        items = harness.load_items([n], 2, "kvh", 8)
        assert len(rows) == len(items) == 26
        for item, row in zip(items, rows):
            assert row["id"] == item["id"] and row["item_hash"] == harness.item_identity(item)
            assert row["n"] == actual_length(tok, item) and row["length"] == n
        assert meta["items"] == hashlib.sha256("\n".join(r["item_hash"] for r in rows).encode()).hexdigest()
        records.extend(rows)
    assert len({r["item_hash"] for r in records}) == 52
    return records


def shared(rows, tok):
    folder = ROOT / "p106-paired/out"
    complete(folder)
    meta = json.loads((folder / "probe.json").read_text())
    assert meta["completed"] and meta["code"] == "0f2d9f594182bb65f393ca3496908aa6f5da00c83e51388d4297d888bdfdae86"
    items = harness.load_items([4096, 8192, 16384], 1, "kvh", 8)
    ids = [harness.item_identity(it) for it in items]
    assert meta["items"] == hashlib.sha256("\n".join(ids).encode()).hexdigest()
    assert len(items) == len(meta["rows"]) == 39
    index = {r["item_hash"]: r for r in rows}
    pairs = []
    for it, key, a in zip(items, ids, meta["rows"]):
        if it["length"] == 8192:
            continue
        b = index[key]
        assert a["task"] == b["task"] and a["length"] == b["length"]
        assert a["n"] == b["n"] == actual_length(tok, it)
        assert a["identity"] == b["identity"] and a["raw"] == b["raw"]
        pairs.append((a, b))
    assert len(pairs) == 26
    return dict(P1=total([x for x, _ in pairs]), P82=total([x for _, x in pairs]),
                P82_wins=sum(b["score"] > a["score"] for a, b in pairs),
                P82_losses=sum(b["score"] < a["score"] for a, b in pairs))


def sensitivity(base, docs):
    # DP over all possible score sums. Never save or use a winning set of item identifiers.
    states = {(0, 0, 0)}
    for row in docs:
        x, y = row["identity"], row["score"]
        assert x in (0, 1) and y in (0, 1)
        states |= {(n+1, a+x, b+y) for n, a, b in states if n < 27}
    result = [100*(base["score"]+b)/(base["full"]+a) for n, a, b in states if n == 27]
    return [min(result), max(result)]


def main():
    assert harness.PROTOCOL == "agnostic:mask=normal"
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    frozen = digest()
    rows = retrieval(tok, frozen)
    paired = shared(rows, tok)
    archive, hashes, _ = load_candidate("p82-audit", tok, files(SRC, CODE, ASSET))
    assert hashes == frozen
    docs = []
    for k, (_, group) in archive.items():
        r = group["corrected"]
        if r["shard"] == "lb":
            docs.append(dict(id=r["id"], item_hash=k, task=r["task"], n=r["n"], length=r["length"],
                             identity=group["full"]["score"], score=r["score"], raw=r["orig"],
                             wire=r["nbytes"], seconds=r["t_total"], peak=r["peak_gb"]))
    assert len(docs) == 39 and len({r["item_hash"] for r in rows + docs}) == 91
    result = dict(complete=True, all=total(rows), paired=paired, docs=total(docs),
                  document_counts=dict(Counter(r["task"] for r in docs)),
                  conditional_P_range=sensitivity(total(rows), docs), hashes=frozen)
    Path("verified-scalars.json").write_text(json.dumps(dict(retrieval=rows, docs=docs), allow_nan=False))
    (OUT / "probe.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
