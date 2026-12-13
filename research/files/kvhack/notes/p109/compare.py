"""Join P29 and the 758 handover by hash on public data. Return only aggregate discrepancies."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p109.anchor import ROOT, OUT, SETS, BASE, ASSET, complete, total
from notes.p107.anchor import BASE as OTHER


def read(part, version, expected):
    folder = ROOT / f"p{version}-{part}"
    complete(folder / "out")
    summary = json.loads((folder / "out/probe.json").read_text())
    data = json.loads((folder / "kvhack/scalars.json").read_text())
    assert summary["hashes"]["code"] == expected and summary["hashes"]["assets"] == ASSET
    assert summary["complete"] and total(data["rows"]) == summary["all"]
    assert len(data["ids"]) == len(data["contexts"]) == len(data["rows"]) == summary["requested"]
    assert hashlib.sha256("\n".join(data["ids"]).encode()).hexdigest() == summary["items"]
    return data


def compare(rows):
    left, right = zip(*rows)
    return dict(ref758=total(left), control1335=total(right),
                better=sum(a["score"] > b["score"] for a, b in rows),
                worse=sum(a["score"] < b["score"] for a, b in rows),
                equal=sum(a["score"] == b["score"] for a, b in rows),
                wire_diff=sum(a["wire"] != b["wire"] for a, b in rows))


def main():
    pairs, ids, contexts, summaries = [], set(), set(), {}
    for part in SETS:
        a, b = read(part, 109, BASE), read(part, 107, OTHER)
        assert a["ids"] == b["ids"] and a["contexts"] == b["contexts"]
        ids.update(a["ids"])
        contexts.update(a["contexts"])
        joint = list(zip(a["rows"], b["rows"]))
        for x, y in joint:
            assert all(x[k] == y[k] for k in ("shard", "raw", "full"))
        pairs.extend(joint)
        summaries[part] = compare(joint)
    assert len(ids) == len(contexts) == len(pairs) == 96
    pooled = compare(pairs)
    assert pooled["ref758"]["full"] == 51 and pooled["ref758"]["raw"] == 148610285568
    per_domain = {k: compare([(x,y) for x,y in pairs if x["shard"] in shards])
                  for k, shards in dict(ruler=("r4", "r8", "r16"), lb=("lb",), mrcr=("mrcr",)).items()}
    assert [a["ref758"]["n"] for a in per_domain.values()] == [33, 39, 24]
    report = dict(complete=True, all=pooled, panels=summaries, domains=per_domain)
    (OUT / "probe.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
