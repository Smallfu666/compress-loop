"""r12a analysis: P and ratio per arm per set, paired deltas, board-weighted score.

Reads the shards pulled back from the job (out/<set>_<arm>.jsonl[.partial]) and the identity baselines the job
copied next to them (out/base_<set>.jsonl). Prints one JSON object on stdout.
"""
import glob
import json
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
METRIC = {"r16": "score", "lb": "token_f1", "mrcr": "difflib"}
WEIGHT = {"r16": 66, "lb": 20, "mrcr": 14}


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path))}


def find(set_, arm):
    for suffix in ("", ".partial"):
        p = os.path.join(OUT, f"{set_}_{arm}.jsonl{suffix}")
        if os.path.exists(p):
            return p, load(p)
    return None, {}


res = {"sets": {}, "arms": {}, "board": {}, "missing": []}
for set_ in ("r16", "lb", "mrcr"):
    bp = os.path.join(OUT, f"base_{set_}.jsonl")
    if not os.path.exists(bp):
        res["missing"].append(f"base_{set_}")
        continue
    base = load(bp)
    for arm in ("r12a_a", "r12a_b"):
        path, run = find(set_, arm)
        if not run:
            res["missing"].append(f"{set_}_{arm}")
            continue
        ids = [i for i in run if i in base]
        m = METRIC[set_]
        P = 100 * sum(run[i][m] for i in ids) / sum(base[i][m] for i in ids)
        res["arms"].setdefault(arm, {})[set_] = dict(
            n=len(ids), P=round(P, 2),
            ratio=round(sum(run[i]["orig"] for i in ids) / sum(run[i]["nbytes"] for i in ids), 2),
            base_sum=round(sum(base[i][m] for i in ids), 3),
            score_sum=round(sum(run[i][m] for i in ids), 3),
            kept_frac=round(sum(run[i]["kept_frac"] for i in ids) / len(ids), 4),
            max_t=round(max(run[i]["t_total"] for i in ids), 1),
            partial=path.endswith(".partial.jsonl"),
            ids=ids,
        )
    a, b = res["arms"].get("r12a_a", {}).get(set_), res["arms"].get("r12a_b", {}).get(set_)
    if a and b:
        ids = sorted(set(a["ids"]) & set(b["ids"]))
        m = METRIC[set_]
        ra, rb = load(find(set_, "r12a_a")[0]), load(find(set_, "r12a_b")[0])
        d = [ra[i][m] - rb[i][m] for i in ids]
        denom = sum(base[i][m] for i in ids)
        res["sets"][set_] = dict(
            n=len(ids), dP=round(100 * sum(d) / denom, 2),
            better=sum(1 for x in d if x > 1e-9), worse=sum(1 for x in d if x < -1e-9),
            equal=sum(1 for x in d if abs(x) <= 1e-9),
            points_per_unit=round(100 / denom, 2),
            moving={i: [round(rb[i][m], 3), round(ra[i][m], 3)] for i in ids if abs(ra[i][m] - rb[i][m]) > 1e-9},
        )


def board(arm, lb_from=None):
    """Weighted board score. A missing set is either held at the other arm's value (lb_from) or dropped and the
    weights renormalised, which is stated in the output."""
    parts, wsum = 0.0, 0.0
    used = {}
    for set_, w in WEIGHT.items():
        row = res["arms"].get(arm, {}).get(set_)
        if row:
            parts += w * row["P"]
            wsum += w
            used[set_] = w
        elif lb_from and lb_from in res["arms"] and set_ in res["arms"][lb_from]:
            parts += w * res["arms"][lb_from][set_]["P"]
            wsum += w
            used[set_] = f"{w} (held at {lb_from})"
    return dict(score=round(parts / wsum, 2), weights=used)


res["board"]["a"] = board("r12a_a", lb_from="r12a_b")
res["board"]["b"] = board("r12a_b")
res["board"]["a_renormalised"] = board("r12a_a")
res["board"]["b_renormalised"] = board("r12a_b")
for arm in res["arms"]:
    for set_ in res["arms"][arm]:
        res["arms"][arm][set_].pop("ids", None)
print(json.dumps(res, indent=1, sort_keys=True))
