"""Bootstrap the P a 30-item official set would show, from a complete dev run.

P = 100 * sum(score) / sum(baseline score) over the sampled items. Two resampling schemes: unstratified (30 items
drawn from all 78) and stratified by task (each task contributes its proportional share, then items are drawn inside
the task). Both use replacement, which is the honest null when the official set is an independent draw.
"""
import argparse
import json
import random


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def p_of(rows, base):
    b = sum(base[r["id"]] for r in rows)
    return 100 * sum(r["score"] for r in rows) / b if b else float("nan")


def allocate(counts, total):
    """Largest-remainder allocation of `total` items over the given strata."""
    n = sum(counts.values())
    raw = {k: total * v / n for k, v in counts.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: total - sum(out.values())]:
        out[k] += 1
    return out


def draws(rows, base, k, n, rng, strata=None):
    for _ in range(n):
        if strata is None:
            yield p_of([rows[rng.randrange(len(rows))] for _ in range(k)], base)
        else:
            pick = []
            for task, cnt in strata.items():
                pool = [r for r in rows if r["task"] == task]
                pick += [pool[rng.randrange(len(pool))] for _ in range(cnt)]
            yield p_of(pick, base)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q / 100 * (len(xs) - 1)))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("identity")
    ap.add_argument("run")
    ap.add_argument("--items", type=int, default=30)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--value", type=float, default=24.97, help="official P to locate in the interval")
    a = ap.parse_args()
    base = {r["id"]: r["score"] for r in load(a.identity)}
    rows = load(a.run)
    rows = [r for r in rows if r["id"] in base]
    print(f"run={a.run} items={len(rows)} P_all={p_of(rows, base):.2f}")
    for key in ("length", "task"):
        groups = {}
        for r in rows:
            groups.setdefault(r[key], []).append(r)
        parts = {k: round(p_of(v, base), 1) for k, v in sorted(groups.items())}
        print(f"P_by_{key} {json.dumps(parts)}")
    rng = random.Random(a.seed)
    for name, strata in (("unstratified", None), ("stratified", allocate({t: sum(r["task"] == t for r in rows)
                                                                          for t in {r["task"] for r in rows}}, a.items))):
        xs = list(draws(rows, base, a.items, a.draws, rng, strata))
        below = 100 * sum(x < a.value for x in xs) / len(xs)
        print(f"{name} n={a.items} draws={len(xs)} mean={sum(xs)/len(xs):.2f} "
              f"p2.5={pct(xs, 2.5):.2f} p50={pct(xs, 50):.2f} p97.5={pct(xs, 97.5):.2f} "
              f"share_below_{a.value}={below:.1f}%")
        if strata:
            print(f"strata {json.dumps(strata, sort_keys=True)}")


if __name__ == "__main__":
    main()
