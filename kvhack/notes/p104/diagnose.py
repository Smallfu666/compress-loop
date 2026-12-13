"""Re-audit aggregate paired outcomes. No generation, tuning, or per-example exports."""
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p58.panels import panel_items
from notes.p101.audit import loadjob, pool
from notes.p101.replay import ROOT, OUT, SRC, CODE, ASSET, SETS, complete, files, REV, harness

JOBS = {"P82": "p82-audit", "P82high": "p82-raudit",
        "P101": "p101-audit", "P102": "p102-audit"}


def load_candidate(job, tok, baseline):
    folder = ROOT / job / "out"
    complete(folder)
    summary = json.loads((folder / "audit.json").read_text())
    hashes = {key: summary[key] for key in ("code", "assets", "code_bytes", "asset_bytes")}
    assert summary["check"]["independent"] and summary["check"]["hashes"] == hashes
    assert summary["check"]["verified_lengths"] == [4096, 16384]
    rows, contexts = {}, set()
    for tag, digest in summary["items"].items():
        name, = [x for x in SETS if tag.endswith(x)]
        info, batch = loadjob(tag, SETS[name], tok, dict(control=baseline, corrected=hashes))
        assert info["items"] == digest
        contexts.update(info["contexts"])
        for panel, group in batch:
            key = group["full"]["item_hash"]
            assert key not in rows
            rows[key] = (panel, group)
    assert len(rows) == len(contexts) == summary["count"] == 96
    totals = pool([g for _, g in rows.values()])
    assert all(totals[k] == summary[k] for k in ("full", "score", "raw", "wire", "P"))
    return rows, hashes, summary["items"]


def ruler(groups, arm):
    def aggregate(rows):
        pos = [g for g in rows if g["full"]["task"].startswith(("niah", "qa"))
               or g["full"]["task"] in ("cwe", "vt")]
        eligible = [g for g in pos if g["full"]["score"] >= .75]
        paired = [g for g in eligible if g["control"]["score"] >= .75]
        failures = lambda subset: sum(g[arm]["score"] <= .25 for g in subset)
        return dict(count=len(rows), full=sum(g["full"]["score"] for g in rows),
                    score=sum(g[arm]["score"] for g in rows),
                    lost_full=sum(g["full"]["score"] == 1 and g[arm]["score"] < 1 for g in rows),
                    severe=[failures(eligible), len(eligible)],
                    paired178=[failures(paired), len(paired)])
    nominal, actual = defaultdict(list), defaultdict(list)
    for g in groups:
        n = g["full"]["n"]
        nominal[str(g["full"]["length"])].append(g)
        actual["4096-8191" if n < 8192 else "8192-12287" if n < 12288 else "12288-16384"].append(g)
    return dict(all=aggregate(groups), nominal={k: aggregate(v) for k, v in nominal.items()},
                actual={k: aggregate(v) for k, v in actual.items()})


def dialogue(rows, markers):
    stats = defaultdict(int)
    assert len(rows) == len(markers) == 24
    for row in rows:
        prefix = markers[row["item_hash"]]
        pred = row["pred"]
        ok = bool(prefix and pred.startswith(prefix))
        stats["marker"] += ok
        stats["score"] += row["score"]
        stats["similarity_sum"] += row["custom"]
        stats["missing_marker_spec"] += not prefix
        if not prefix:
            continue
        body = pred.removeprefix(prefix)
        refs = [r.removeprefix(prefix) for r in row["answer"]]
        stats["unprefixed_reference"] += not all(x.startswith(prefix) for x in row["answer"])
        for limit in (16, 64):
            valid = [r for r in refs if len(r) >= limit]
            stats[f"eligible{limit}"] += bool(valid)
            stats[f"prefix_and_body{limit}"] += ok and any(body.startswith(r[:limit]) for r in valid)
        stats["prefix_and_whole_body"] += ok and any(r and body.startswith(r) for r in refs)
    return dict(stats)


def compare(left, right):
    assert left.keys() == right.keys()
    out = defaultdict(int)
    for k, (p, g) in left.items():
        panel, other = right[k]
        assert panel == p
        for name in ("full", "control"):
            assert all(g[name][v] == other[name][v] for v in ("item_hash", "pred", "score", "n", "nbytes"))
        a, b = g["corrected"], other["corrected"]
        out["different_bytes"] += a["nbytes"] != b["nbytes"]
        out["different_predictions"] += a["pred"] != b["pred"]
        out["wins"] += a["score"] > b["score"]
        out["losses"] += a["score"] < b["score"]
        out["ties"] += a["score"] == b["score"]
    return dict(out)


def main():
    assert harness.PROTOCOL == "agnostic:mask=normal"
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL, revision=REV, local_files_only=True)
    baseline = files(SRC, CODE, ASSET)
    markers = {harness.item_identity(it): it.get("random_string_to_prepend", "")
               for p in SETS["talk"] for _, it, _ in panel_items(p, tok)}
    allrows, report = {}, dict(control=baseline, hashes={}, inputs={}, arms={})
    for label, job in JOBS.items():
        batch, hashes, items = load_candidate(job, tok, baseline)
        allrows[label] = batch
        report["hashes"][label] = hashes
        report["inputs"][label] = items
        arms = {label: "corrected"}
        if label == "P82":
            arms.update(identity="full", ref178="control")
        for key, arm in arms.items():
            r = [g for p, g in batch.values() if p in ("pilot", "confirm")]
            d = [g[arm] for p, g in batch.values() if p in SETS["talk"]]
            assert len(r) == 33 and all(x["shard"] == "mrcr" for x in d)
            report["arms"][key] = dict(ruler=ruler(r, arm), mrcr=dialogue(d, markers))
        print("rechecked", label, flush=True)
    report["vs_P82high"] = {k: compare(v, allrows["P82high"])
                             for k, v in allrows.items() if k != "P82high"}
    (OUT / "probe.json").write_text(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
