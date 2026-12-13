"""Price a single three-pass candidate on both screens with complete matched inputs."""
import json
import math
import sys
from pathlib import Path

REV = "b968826d9c46dd6066d109eabc6255188de91218"


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def index(path):
    rows = load(path)
    if any(r["protocol"] != "agnostic:mask=normal:model=Qwen/Qwen3-8B@" + REV for r in rows):
        raise ValueError(f"unexpected protocol in {path}")
    result = {r["id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate input in {path}")
    return result


def validate(pair):
    for row in pair.values():
        hits = [ref.lower() in row["pred"].lower() for ref in row["answer"]]
        score = max(hits) if row["task"].startswith(("lb_", "qa")) else sum(hits) / len(hits)
        if not math.isclose(score, row["score"]) or min(row["orig"], row["nbytes"]) <= 0:
            raise ValueError(f"bad score or byte count for {row['id']}")
    if len({(r["id"], r["orig"], r["n"], tuple(r["answer"])) for r in pair.values()}) != 1:
        raise ValueError("different inputs within a pair")
    if pair["tight"]["kept_frac"] != pair["control"]["kept_frac"]:
        raise ValueError("different kept fractions")


def merge(plain, mixed, full, c29, c30):
    tight = index(full)
    previous = index(Path(c29) / "r16_c29_pass3.jsonl")
    side = index(Path(c30) / "r16_c30_side.jsonl")
    raw = index(Path(c30) / "base_r16.jsonl")
    rows = []
    ruler, other = load(plain), load(mixed)
    if len(ruler) != 13 or len(tight) != 13 or any(r["shard"] != "r16" for r in ruler):
        raise ValueError("expected 13 RULER inputs for each coder")
    if any(r["shard"] not in ("lb", "mrcr") for r in other):
        raise ValueError("unexpected mixed slice")
    for line in ruler + other:
        if line["revision"] != REV or line["protocol"] != "agnostic:mask=normal":
            raise ValueError("different model or protocol")
        pair = line["arms"]
        validate(pair)
        uid = pair["identity"]["id"]
        if line["shard"] == "r16":
            for r in (tight[uid], previous[uid], side[uid], raw[uid]):
                if r["item_hash"] != line["item_hash"]:
                    raise ValueError(f"item hash mismatch for {uid}")
            if raw[uid]["pred"] != pair["identity"]["pred"]:
                raise ValueError(f"identity mismatch for {uid}")
            if len({side[uid]["pred"], previous[uid]["pred"], pair["control"]["pred"]}) != 1:
                raise ValueError(f"control mismatch for {uid}")
            pair = dict(identity=raw[uid], control=side[uid], tight=tight[uid],
                        plain_tight=pair["tight"], previous=previous[uid])
            validate(pair)
        rows.append((line["shard"], line["item_hash"], pair))
    if len(rows) != 26 or len({key for _, key, _ in rows}) != 26:
        raise ValueError("expected 26 distinct item hashes")
    return rows


def report(rows):
    for shard, size in [("r16", 13), ("mrcr", 6), ("lb", 7), ("all", 26)]:
        sample = [p for label, _, p in rows if shard in ("all", label)]
        if len(sample) != size:
            raise ValueError(f"incomplete {shard} slice")

        def total(arm, field):
            return sum(p[arm][field] for p in sample)

        if shard == "r16":
            print("c29 ratio", total("previous", "orig") / total("previous", "nbytes"))
            print("tight predictions differing between H200 plain and H100 ctx",
                  sum(p["tight"]["pred"] != p["plain_tight"]["pred"] for p in sample))
        for name in ("control", "tight"):
            nbytes = total(name, "nbytes")
            ratio = total(name, "orig") / nbytes
            saved = 100 * (1 - nbytes / total("control", "nbytes"))
            points = total(name, "score")
            base = total("identity", "score")
            p = 100 * points / base if base else float("nan")
            worst = max(pair[name]["t_total"] for pair in sample)
            changes = sum(pair[name]["score"] != pair["control"]["score"] for pair in sample)
            print(f"{shard} {name} n={size} bytes={nbytes} ratio={ratio:.3f} saved={saved:.3f}% "
                  f"sum={points:.3f}/{base:.3f} P={p:.3f} changes={changes} worst={worst:.2f}s")


if __name__ == "__main__":
    report(merge(*sys.argv[1:]))
