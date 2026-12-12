"""On NCHC, combine the three completed public panels with matching candidate digests."""
import json
import math
import sys
from pathlib import Path


def pool(paths):
    inputs = [json.loads(Path(p).read_text()) for p in paths]
    assert len(inputs) == 3 and {p["panel"] for p in inputs} == {"lb", "mrcr", "ruler"}
    for field in ("ids", "contexts"):
        values = [v for p in inputs for v in p[field]]
        assert len(set(values)) == len(values)
    keys = set(inputs[0]["report"]["all"])
    assert keys == {"full", "control", *inputs[0]["hashes"]}
    for p in inputs:
        assert p["hashes"] == inputs[0]["hashes"] and set(p["report"]["all"]) == keys
        assert p["report"]["all"] == p["report"]["in_range"]
        assert len(p["contexts"]) == len(p["ids"]) == p["report"]["all"]["full"]["count"]
    totals = {}
    for arm in sorted(keys):
        rows = [p["report"]["all"][arm] for p in inputs]
        tallies = ("count", "raw", "wire", "loss_vs_control", "gain_vs_control", "loss_vs_full", "gain_vs_full")
        t = {k: sum(r[k] for r in rows) for k in tallies}
        t["score"] = math.fsum(r["score"] for r in rows)
        t["ratio"] = t["raw"]/t["wire"]
        t["worst"] = max(r["slowest"] for r in rows)
        t["peak"] = max(r["peak"] for r in rows)
        totals[arm] = t
    denom = totals["full"]["score"]
    for arm, t in totals.items():
        assert t["raw"] == totals["full"]["raw"] and t["count"] == totals["full"]["count"]
        t["P"] = 100*t["score"]/denom if denom > 0 else None
    weak = [p["panel"] for p in inputs if not p["report"]["all"]["full"]["score"]]
    return {"totals": totals, "zero_baseline_panels": weak, "hashes": inputs[0]["hashes"],
            "panel_digests": {p["panel"]: p["items"] for p in inputs}}


if __name__ == "__main__":
    print(json.dumps(pool(sys.argv[1:]), indent=2, allow_nan=False))
