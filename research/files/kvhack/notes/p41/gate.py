"""Run on NCHC after a complete P36 panel to compare the two matched arms."""
import json
from pathlib import Path


def gate(root):
    report = json.loads((root / "summary.json").read_text())
    arms = report["report"]["all"]
    rows = [json.loads(line) for line in (root / "pairs.jsonl").read_text().splitlines()]
    assert report["ids"] == [row["full"]["item_hash"] for row in rows]
    assert len(rows) == arms["full"]["count"] and len(rows) > 0
    assert all(row["refs"]["nbytes"] > row["core"]["nbytes"] for row in rows)
    assert all(row["refs"]["kept_frac"] > row["core"]["kept_frac"] for row in rows)
    wins = sum(row["refs"]["score"] > row["core"]["score"] for row in rows)
    losses = sum(row["refs"]["score"] < row["core"]["score"] for row in rows)
    cand = arms["refs"]
    diff = cand["score"] - arms["core"]["score"]
    enough = arms["full"]["score"] > 0
    passed = (enough and diff > 0 and cand["P"] >= 95 and cand["ratio"] >= 200
              and cand["peak"] <= 29 and cand["slowest"] < 60)
    return dict(panel=report["panel"], informative=enough, wins=wins, losses=losses,
                score_delta=diff, incremental_bytes=cand["wire"]-arms["core"]["wire"],
                refs=cand, advance=passed)


if __name__ == "__main__":
    root = Path("../out")
    data = json.dumps(gate(root), indent=2, allow_nan=False)
    (root / "gate.json").write_text(data)
    print(data, flush=True)
