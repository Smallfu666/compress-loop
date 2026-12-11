"""Compare complete runs on identical items. Legacy logs need a new baseline/run."""
import argparse
import json


def load_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def index_rows(rows):
    out = {}
    for r in rows:
        if r["id"] in out:
            raise ValueError(f"duplicate item: {r['id']}")
        if not r.get("item_hash") or not r.get("protocol"):
            raise ValueError("missing item identity or protocol; rerun baseline and candidate")
        out[r["id"]] = r
    if not out:
        raise ValueError("empty run")
    if len({r["protocol"] for r in out.values()}) != 1:
        raise ValueError("mixed evaluation protocols in one run")
    return out


def match_rows(base_rows, rows, partial=False):
    base, run = index_rows(base_rows), index_rows(rows)
    missing, extra = base.keys() - run.keys(), run.keys() - base.keys()
    if extra or (missing and not partial):
        raise ValueError(f"item sets differ: missing={len(missing)}, extra={len(extra)}")
    for i, r in run.items():
        for k in ("protocol", "item_hash"):
            if r[k] != base[i][k]:
                raise ValueError(f"{k} differs for {i}")
    return base, run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--partial", action="store_true", help="diagnostic subset only; never a full score")
    args = ap.parse_args()
    base_rows = load_rows(args.baseline)
    for path in args.runs:
        base, run = match_rows(base_rows, load_rows(path), partial=args.partial)
        rows = list(run.values())
        b = sum(base[r["id"]]["score"] for r in rows)
        if b <= 0:
            raise ValueError("baseline score sum must be positive")
        s = sum(r["score"] for r in rows)
        ratio = sum(r["orig"] for r in rows) / sum(r["nbytes"] for r in rows)
        by = {}
        for r in rows:
            g = by.setdefault(r["task"], [0.0, 0.0])
            g[0] += r["score"]; g[1] += base[r["id"]]["score"]
        lost = " ".join(f"{t}:{100 * x / y:.0f}" for t, (x, y) in sorted(by.items()) if y and x < y)
        label = "PARTIAL" if args.partial else "COMPLETE"
        print(f"{path.split('/')[-1]:28s} {label} n={len(rows)}/{len(base)} ratio={ratio:6.2f} perf={100 * s / b:6.2f} "
              f"maxt={max(r['t_total'] for r in rows):5.1f} kept={sum(r['kept_frac'] for r in rows) / len(rows):.3f} lost[{lost}]")


if __name__ == "__main__":
    main()
