"""Performance of a run against the uncompressed run on the same items: python tools/compare.py base.jsonl run.jsonl..."""
import json
import sys

base = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
for path in sys.argv[2:]:
    rows = [r for r in map(json.loads, open(path)) if r["id"] in base]
    if not rows:
        continue
    b = sum(base[r["id"]]["score"] for r in rows)
    s = sum(r["score"] for r in rows)
    ratio = sum(r["orig"] for r in rows) / sum(r["nbytes"] for r in rows)
    by = {}
    for r in rows:
        g = by.setdefault(r["task"], [0.0, 0.0])
        g[0] += r["score"]; g[1] += base[r["id"]]["score"]
    lost = " ".join(f"{t}:{100 * x / y:.0f}" for t, (x, y) in sorted(by.items()) if y and x < y)
    print(f"{path.split('/')[-1]:28s} n={len(rows):3d} ratio={ratio:6.2f} perf={100 * s / b:6.2f} "
          f"maxt={max(r['t_total'] for r in rows):5.1f} kept={sum(r['kept_frac'] for r in rows) / len(rows):.3f} lost[{lost}]")
