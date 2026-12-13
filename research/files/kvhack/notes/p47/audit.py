"""Check visible counts against the two budget choices, including forced positions."""
import json
from pathlib import Path

out = Path("../out")
data = json.loads((out / "summary.json").read_text())
rows = [json.loads(line)["route"] for line in (out / "pairs.jsonl").read_text().splitlines()]
assert rows and [r["item_hash"] for r in rows] == data["ids"]
hit = {".045": 0, ".075": 0}
for r in rows:
    n = r["n"]
    count = round(r["kept_frac"] * 288 * n)
    arms = [k for k in hit if 4 * 288 + round(float(k) * 288 * (n - 4)) == count]
    assert len(arms) == 1, (n, count)
    hit[arms[0]] += 1
report = data["report"]["all"]["route"]
ok = (report["P"] is not None and report["P"] >= 95 and report["ratio"] > 200
      and report["peak"] <= 29 and report["slowest"] < 60)
result = dict(counts=hit, passed=ok, summary=report)
(out / "audit.json").write_text(json.dumps(result, allow_nan=False, indent=2))
print(result)
