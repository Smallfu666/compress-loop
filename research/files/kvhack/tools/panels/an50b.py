"""panel50 with the official MRCR grade (prefix gate + difflib on the body) instead of substring; LB by substring and token F1."""
import json, os, sys, difflib, re, collections
R = os.path.expanduser("~/ivan_kvhack/sink/.runs")
def ld(p): return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}
def ans(r): return r["answer"] if isinstance(r["answer"], list) else [r["answer"]]
def sub(r): a = ans(r); return sum(str(x).lower() in (r.get("pred") or "").lower() for x in a) / len(a)
def f1(r):
    p = re.findall(r"\w+", (r.get("pred") or "").lower()); best = 0
    for a in ans(r):
        g = re.findall(r"\w+", str(a).lower()); c = sum((collections.Counter(p) & collections.Counter(g)).values())
        if c: pr, rc = c / len(p), c / len(g); best = max(best, 2 * pr * rc / (pr + rc))
    return best
def mrcr(r):
    pred = r.get("pred") or ""; out = 0
    for a in ans(r):
        a = str(a); pre = a[:10]
        if pred.startswith(pre):
            out = max(out, difflib.SequenceMatcher(None, pred[10:], a[10:], autojunk=False).ratio())
    return out
fam = lambda s: "RULER" if s[0] == "r" else ("MRCR" if s.startswith("mr") else "LB")
ref = {}
for l in open(os.path.expanduser("~/ivan_kvhack/sink/kvhack/data/sub4090/panel50.jsonl")):
    k = json.loads(l)["id"]; s, i = k.split("|", 1)
    I = ld(f"{R}/s1/{s}_identity.jsonl").get(i) or ld(f"{R}/s2/{s}_identity.jsonl").get(i)
    A = ld(f"{R}/s1/{s}_k20_q4.jsonl").get(i) or ld(f"{R}/s2/{s}_k20_q4.jsonl").get(i)
    ref[k] = (s, I, A)
def metric(f, r):
    return {"RULER": sub, "MRCR": mrcr, "LB": sub, "LBf1": f1}[f](r)
def show(name, rows):
    out = []; o = n = 0
    for f in ("RULER", "LB", "LBf1", "MRCR"):
        num = den = 0
        for k, (s, I, A) in ref.items():
            r = rows.get(k)
            if r is None or fam(s) != f.replace("f1", ""): continue
            num += metric(f, r); den += metric(f, I)
            if f != "LBf1": o += r["orig"]; n += r["nbytes"]
        out.append("%s %5.1f" % (f, 100 * num / max(den, 1e-9)))
    print("%-10s x%6.1f  %s" % (name, o / max(n, 1), "  ".join(out)))
show("k20", {k: A for k, (s, I, A) in ref.items()})
for arm in sys.argv[1:]:
    show(arm, ld(f"{R}/p50/{arm}.jsonl"))
