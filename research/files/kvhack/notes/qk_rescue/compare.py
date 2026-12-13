"""Match two partial #92 runs without rerunning identity or silently dropping prompts."""
import json
import math
import sys
from pathlib import Path

REV = "b968826d9c46dd6066d109eabc6255188de91218"


def load(path, names):
    result = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r["protocol"] != "agnostic:mask=normal" or r["revision"] != REV or set(r["arms"]) != set(names):
            raise ValueError("incompatible run")
        ids = {a["id"] for a in r["arms"].values()}
        if len(ids) != 1:
            raise ValueError("unaligned arms")
        key = r["shard"], ids.pop(), r["item_hash"]
        if key in result:
            raise ValueError("duplicate item")
        for arm in r["arms"].values():
            hits = [ref.lower() in arm["pred"].lower() for ref in arm["answer"]]
            score = max(hits) if arm["task"].startswith(("qa", "lb_")) else sum(hits) / len(hits)
            if not math.isclose(score, arm["score"]) or min(arm["nbytes"], arm["orig"]) <= 0:
                raise ValueError("score or byte count mismatch")
        result[key] = r["arms"]
    return result


def merge(first, retry):
    pairs = load(first, ["identity", "p20", "p16", "f_p16"])
    extra = load(retry, ["qkf_p16"])
    if pairs.keys() != extra.keys():
        raise ValueError("the two runs cover different prompts")
    for key, pair in pairs.items():
        pair.update(extra[key])
        if len({r["orig"] for r in pair.values()}) != 1:
            raise ValueError("different original cache sizes")
        for field in ("nbytes", "kept_frac"):
            if pair["qkf_p16"][field] != pair["f_p16"][field]:
                raise ValueError(f"QK changed {field}")
    return pairs


def summarize(pairs):
    for label, count in (("r4", 13), ("lb", 3), ("mrcr", 3), ("all", 19)):
        rows = [pair for (shard, _, _), pair in pairs.items() if label in ("all", shard)]
        if len(rows) != count:
            raise ValueError(f"incomplete {label} slice")

        def total(name, field):
            return sum(r[name][field] for r in rows)

        base = total("identity", "score")
        for name in rows[0]:
            score = total(name, "score")
            ratio = total(name, "orig") / total(name, "nbytes")
            p = f"{100 * score / base:.3f}" if base else "undefined"
            worst = max(r[name]["t_total"] for r in rows)
            losses = sum(r[name]["score"] < r["p20"]["score"] for r in rows)
            gains = sum(r[name]["score"] > r["p20"]["score"] for r in rows)
            print(f"{label} {name} n={count} sum={score:.3f}/{base:.3f} P={p} ratio={ratio:.3f} "
                  f"max_s={worst:.2f} losses_vs_p20={losses} gains_vs_p20={gains}")


if __name__ == "__main__":
    summarize(merge(*sys.argv[1:]))
