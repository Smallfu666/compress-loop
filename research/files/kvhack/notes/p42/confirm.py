"""Pool disjoint finished generation reports on NCHC and recheck the actual pack."""
import hashlib
import json
import math
from pathlib import Path
import sys


def verify(paths):
    panels = [json.loads(path.read_text()) for path in paths]
    assert len(panels) == 4 and {p["panel"] for p in panels} == {"pilot", "confirm", "lb", "mrcr"}
    for key in ("ids", "contexts"):
        items = [item for p in panels for item in p[key]]
        assert len(items) == len(set(items))
    digest = panels[0]["hashes"]["pair"]
    totals = {}
    for name in ("full", "control", "bf16", "pair"):
        data = [p["report"]["all"][name] for p in panels]
        t = {key: sum(row[key] for row in data) for key in ("count", "raw", "wire", "gain_vs_full", "loss_vs_full")}
        t["score"] = math.fsum(row["score"] for row in data)
        t["peak"] = max(row["peak"] for row in data)
        t["worst"] = max(row["slowest"] for row in data)
        t["ratio"] = t["raw"] / t["wire"]
        totals[name] = t
    for path, p in zip(paths, panels):
        pack = (path.parent / "pair" / "compress.py").read_bytes()
        assert p["hashes"]["pair"] == digest and hashlib.sha256(pack).hexdigest() == digest["code"]
        assert len(pack) == digest["code_bytes"] and 0 < len(pack) <= (1 << 20)
        assert p["report"]["all"] == p["report"]["in_range"]
        assert len(p["ids"]) == len(p["contexts"]) == p["report"]["all"]["full"]["count"]
        assert p["report"]["all"]["control"]["wire"] == p["report"]["all"]["pair"]["wire"]
        assert p["torch"] == panels[0]["torch"] and p["transformers"] == panels[0]["transformers"]
        assert p["items"] == hashlib.sha256("\n".join(p["ids"]).encode()).hexdigest()
    base = totals["full"]["score"]
    candidate = totals["pair"]
    relative = 100 * candidate["score"] / base if base else None
    core = [p for p in panels if p["panel"] in ("pilot", "confirm")]
    language = [p for p in panels if p["panel"] in ("lb", "mrcr")]
    positive = any(p["informative"] for p in language)
    # A failed dialogue panel cannot disappear into an average. If its substring
    # denominator vanishes, retain its auxiliary result for separate human review.
    failures = [p["panel"] for p in language if p["informative"] and p["report"]["all"]["pair"]["P"] < 95]
    passed = (all(p["passed"] for p in core) and positive and not failures
              and relative is not None and relative >= 95 and candidate["ratio"] > 200
              and candidate["peak"] <= 29 and candidate["worst"] < 60
              and candidate["score"] > totals["control"]["score"])
    return dict(**digest, P=relative, ratio=candidate["ratio"], totals=totals, passed=passed,
                below_threshold=failures, zero_baseline=[p["panel"] for p in panels if not p["informative"]],
                evidence={p["panel"]: p["items"] for p in panels})


if __name__ == "__main__":
    print(json.dumps(verify([Path(p) for p in sys.argv[1:]]), allow_nan=False, indent=2))
