"""Offline check of per-item adaptive keep: does a compress-time signal predict which items a lower keep breaks?"""
import json, os, sys
R = os.environ.get("RUNS", ".runs")
def sc(r):
    a = r.get("answer", r.get("answers", r.get("reference"))); a = a if isinstance(a, list) else [a]
    p = (r.get("pred") or "").lower(); return sum(str(x).lower() in p for x in a) / len(a)
def load(s, arm):
    for d in ("s1", "s2"):
        f = f"{R}/{d}/{s}_{arm}.jsonl"
        if os.path.exists(f): return {r["id"]: r for r in map(json.loads, open(f))}
sig = {r["id"]: r for r in map(json.loads, open(f"{R}/sig.jsonl"))}
low = sys.argv[1] if len(sys.argv) > 1 else "k16r_q4"
SETS = ["r2", "r3", "mrdev", "mrval", "mrtest", "b2dev", "b2val", "b2test"]
rows = []
for s in SETS:
    I, A, B = load(s, "identity"), load(s, "k20_q4"), load(s, low)
    if not (I and A and B): continue
    for i in B:
        k = f"{s}|{i}"
        if k not in sig or i not in A: continue
        rows.append(dict(set=s, id=i, si=sc(I[i]), sa=sc(A[i]), sb=sc(B[i]), oa=A[i]["orig"], ba=A[i]["nbytes"],
                         bb=B[i]["nbytes"], **{x: sig[k][x] for x in sig[k] if x != "id"}))
bench = lambda s: "RULER" if s[0] == "r" and s[1] != "" and not s.startswith("mr") else ("MRCR" if s.startswith("mr") else "LB")
for r in rows:
    r["flip"] = int(r["sa"] >= .999 and r["sb"] < .999); r["gain"] = int(r["sa"] < .999 and r["sb"] >= .999)
    r["dmg"] = r["sa"] - r["sb"]
print("items", len(rows), "flips", sum(r["flip"] for r in rows), "gains", sum(r["gain"] for r in rows), "arm", low)
print("flips per set:", {s: sum(r["flip"] for r in rows if r["set"] == s) for s in SETS})
def auc(key, sign=1):
    pos = [sign * r[key] for r in rows if r["flip"]]; neg = [sign * r[key] for r in rows if not r["flip"]]
    if not pos: return float("nan")
    return sum((p > q) + .5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))
feats = ["ev16", "ev20", "evg16", "ent", "sstd", "smean", "n", "thr16"]
extra = {"d_ev": lambda r: r["ev16"] - r["ev20"], "d_thr": lambda r: r["thr20"] - r["thr16"], "d_evg": lambda r: r["evg16"] - r["evg20"]}
for k, fn in extra.items():
    for r in rows: r[k] = fn(r)
print("\nAUC for predicting flips (0.5 = chance; >0.5 means higher signal -> more flips):")
for k in feats + list(extra):
    print("  %-6s %.3f" % (k, auc(k)))
def policy(pick):  # pick(r) -> True means use the low keep
    S = sum(r["sb"] if pick(r) else r["sa"] for r in rows); SI = sum(r["si"] for r in rows)
    O = sum(r["oa"] for r in rows); Bt = sum(r["bb"] if pick(r) else r["ba"] for r in rows)
    fl = sum(r["flip"] for r in rows if pick(r)); g = sum(r["gain"] for r in rows if pick(r))
    return 100 * S / SI, O / Bt, fl, g, sum(map(pick, rows))
print("\npolicy                      P      ratio  lost/gained vs keep .20  items at low keep")
for name, pk in [("all keep .20", lambda r: False), ("all " + low, lambda r: True), ("oracle (no flips)", lambda r: not r["flip"])]:
    print("  %-24s %6.2f %7.2f   %d / %d   %d" % ((name,) + policy(pk)))
key = sys.argv[2] if len(sys.argv) > 2 else "ev16"
vals = sorted(r[key] for r in rows)
for q in (.3, .5, .7, .85):
    t = vals[int(q * len(vals))]
    print("  %-24s %6.2f %7.2f   %d / %d   %d" % (("%s <= q%.2f" % (key, q),) + policy(lambda r, t=t: r[key] <= t)))
# leave-one-benchmark-out: threshold that keeps half the training items at low keep with fewest flips per item
