"""Pair P08 records: python pair.py TIGHT CONTROL C30_DIR BASE_DIR. CPU only.

The control for an item is the same-job control row if there is one, else the cached c30_side row. A cached row
is used only if id, item hash (when it has one), orig, n, protocol and revision all match. Identity rows come from
the cached baseline directory and must match the same way.
"""
import json
import sys
from pathlib import Path

REV = "b968826d9c46dd6066d109eabc6255188de91218"
PROTOCOL = "agnostic:mask=normal:model=Qwen/Qwen3-8B@" + REV
FILES = {"mrcr": ("mrcr_c30_side.jsonl", "mrcr.jsonl"), "mval": (None, "mval.jsonl"),
         "r8": ("r8_c30_side.jsonl", "r8.jsonl"), "lb": (None, "lb.jsonl")}


def rows(path):
    return {r["id"]: r for r in map(json.loads, Path(path).read_text().splitlines())}


def same(ref, row, what):
    for k in ("orig", "n"):
        if ref[k] != row[k]:
            raise ValueError(f"{what} {row['id']}: {k} {ref[k]} != {row[k]}")
    if ref.get("item_hash") and ref["item_hash"] != row["item_hash"]:
        raise ValueError(f"{what} {row['id']}: item hash differs")
    if ref.get("protocol", PROTOCOL) != PROTOCOL:
        raise ValueError(f"{what} {row['id']}: protocol {ref.get('protocol')}")


def main(tight, control, c30, base):
    tight, control = rows(tight), rows(control)
    for r in [*tight.values(), *control.values()]:
        assert r["protocol"] == PROTOCOL and r["revision"] == REV, r["id"]
    fams, checks = {}, []
    for rid, t in tight.items():
        side_file, base_file = FILES[t["shard"]]
        ident = rows(Path(base) / base_file)[rid]
        same(ident, t, "identity")
        cached = rows(Path(c30) / side_file).get(rid) if side_file else None
        if cached is not None:
            same(cached, t, "c30_side")
        if rid in control:
            c, src = control[rid], "job"
            if cached is not None:
                checks.append((rid, cached["pred"] == c["pred"], cached["nbytes"], c["nbytes"]))
        elif cached is not None:
            c, src = cached, "c30_side"
        else:
            print("no control for", rid)
            continue
        same(c, t, "control")
        assert c["kept_frac"] == t["kept_frac"] or src == "c30_side", rid
        f = fams.setdefault(t["shard"], dict(n=0, ident=0.0, ctl=0.0, tight=0.0, gain=0, loss=0, orig=0, bc=0, bt=0,
                                             tmax=0.0, src=set()))
        f["n"] += 1
        f["ident"] += ident["score"]
        f["ctl"] += c["score"]
        f["tight"] += t["score"]
        f["gain"] += t["score"] > c["score"]
        f["loss"] += t["score"] < c["score"]
        f["orig"] += t["orig"]
        f["bc"] += c["nbytes"]
        f["bt"] += t["nbytes"]
        f["tmax"] = max(f["tmax"], t["t_total"])
        f["src"].add(src)
        if t["score"] != c["score"]:
            print(f"  {t['shard']} {rid}: control {c['score']:.2f} -> tight {t['score']:.2f}")
    total = {k: sum(f[k] for f in fams.values()) for k in ("n", "ident", "ctl", "tight", "gain", "loss", "orig",
                                                            "bc", "bt")}
    total["tmax"] = max(f["tmax"] for f in fams.values())
    total["src"] = set().union(*(f["src"] for f in fams.values()))
    pct = lambda a, b: f"{100 * a / b:6.2f}" if b else "   n/a"  # noqa: E731
    print("family  n  identity  control (P)        tight (P)          +/-   ratio ctl -> tight   saved   max t")
    for name, f in [*fams.items(), ("pooled", total)]:
        print(f"{name:7s} {f['n']:2d} {f['ident']:7.3f}  {f['ctl']:7.3f} ({pct(f['ctl'], f['ident'])})  "
              f"{f['tight']:7.3f} ({pct(f['tight'], f['ident'])})  +{f['gain']}/-{f['loss']}  "
              f"{f['orig'] / f['bc']:7.3f} -> {f['orig'] / f['bt']:7.3f}  {1 - f['bt'] / f['bc']:6.2%}  "
              f"{f['tmax']:5.1f}s  [{','.join(sorted(f['src']))}]")
    print(f"pooled bytes: control {total['bc']:,} tight {total['bt']:,}")
    for rid, pred_same, nb_cached, nb_job in checks:
        print(f"cache check {rid}: same prediction {pred_same}, bytes cached {nb_cached:,} job {nb_job:,}")


if __name__ == "__main__":
    main(*sys.argv[1:])
