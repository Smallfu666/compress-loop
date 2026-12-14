"""P of each run under several candidate scorers, to find the one that reproduces the board.

python tools/scorers.py base.jsonl run.jsonl [run.jsonl ...]
P = 100 * sum(run scores) / sum(base scores) over the items both files share.
"""
import difflib
import json
import re
import sys


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip(" \n\t.*:")


def ratio(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def substring(pred, refs, task):
    # The harness's scorer: qa takes the best reference, the other tasks the fraction of references found.
    hits = [norm(r) in norm(pred) for r in refs]
    return float(max(hits)) if task.startswith(("qa", "lb_")) else sum(hits) / len(refs)


SCORERS = {
    "substring": substring,
    "all_refs": lambda p, refs, t: float(all(norm(r) in norm(p) for r in refs)),
    "exact": lambda p, refs, t: float(any(norm(p) == norm(r) for r in refs)),
    "difflib_max": lambda p, refs, t: max(ratio(p, r) for r in refs),
    "difflib_mean": lambda p, refs, t: sum(ratio(p, r) for r in refs) / len(refs),
    "difflib_joined": lambda p, refs, t: ratio(p, ", ".join(refs)),
}


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path)) if "pred" in r}


def main():
    base = load(sys.argv[1])
    print("run".ljust(28), "items", " ".join(f"{k:>14s}" for k in SCORERS), "  same_pred  sim_to_base")
    for path in sys.argv[2:]:
        run = load(path)
        ids = [i for i in run if i in base]
        if not ids:
            print(path, "no shared items")
            continue
        cells = []
        for f in SCORERS.values():
            sb = sum(f(base[i]["pred"], base[i]["answer"], base[i]["task"]) for i in ids)
            sr = sum(f(run[i]["pred"], run[i]["answer"], run[i]["task"]) for i in ids)
            cells.append(100 * sr / sb if sb else float("nan"))
        same = sum(run[i]["pred"] == base[i]["pred"] for i in ids)
        sim = sum(ratio(run[i]["pred"], base[i]["pred"]) for i in ids) / len(ids)
        name = path.rsplit("/", 1)[-1][:28]
        print(name.ljust(28), f"{len(ids):5d}", " ".join(f"{c:14.2f}" for c in cells), f"  {same:9d}  {sim:11.4f}")


if __name__ == "__main__":
    main()
