"""panel50: fixed 50-item panel. RULER 20 / MRCR 15 / LongBench 15; about 2/3 long (ctx >= 6000 tokens) in each;
identity score > 0; round-robin over sub-tasks inside each (family, length) cell, sha256(id) order. No outcome is read
other than the identity score."""
import hashlib, json, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.expanduser("~/ivan_kvhack/sink/kvhack"))
import harness
R = os.path.expanduser("~/ivan_kvhack/sink/.runs"); D = os.path.expanduser("~/ivan_kvhack/sink/kvhack/data/sub4090")
def ld(d, s, a):
    p = f"{R}/{d}/{s}_{a}.jsonl"
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}
def sc(r):
    a = r["answer"] if isinstance(r["answer"], list) else [r["answer"]]
    return sum(str(x).lower() in (r.get("pred") or "").lower() for x in a) / len(a)
src = {}
for s, skip in (("r2", 2), ("r3", 4)):
    for it in harness.load_items([4096, 8192], 2, "kvh", skip): src[(s, it["id"])] = it
for s in ["mrdev", "mrval", "mrtest", "b2dev", "b2val"]:
    for l in open(f"{D}/{s}-le12k.jsonl"):
        r = json.loads(l); src[(s, r["id"])] = r
fam = lambda s: "RULER" if s[0] == "r" else ("MRCR" if s.startswith("mr") else "LB")
cells = defaultdict(lambda: defaultdict(list))
for (s, i), it in src.items():
    I = ld("s1", s, "identity").get(i) or ld("s2", s, "identity").get(i)
    A = ld("s1", s, "k20_q4").get(i) or ld("s2", s, "k20_q4").get(i)
    if not I or not A or sc(I) <= 0: continue
    cells[(fam(s), "long" if A["n"] >= 6000 else "short")][it["task"]].append((s, i))
for k in sorted(cells): print(k, {t: len(v) for t, v in cells[k].items()})
Q = {("RULER", "short"): 7, ("RULER", "long"): 17, ("MRCR", "short"): 7, ("MRCR", "long"): 6, ("LB", "short"): 3, ("LB", "long"): 10}
pick = []
for cell, q in Q.items():
    tasks = {t: sorted(v, key=lambda x: hashlib.sha256(f"{x[0]}|{x[1]}".encode()).hexdigest()) for t, v in cells[cell].items()}
    order = sorted(tasks, key=lambda t: hashlib.sha256(t.encode()).hexdigest())
    got, r = [], 0
    while len(got) < q and any(len(v) > r for v in tasks.values()):
        for t in order:
            if len(got) < q and len(tasks[t]) > r: got.append(tasks[t][r])
        r += 1
    print(cell, "picked", len(got), "of", q)
    pick += got
with open(f"{D}/panel50.jsonl", "w") as fh:
    for s, i in pick:
        it = dict(src[(s, i)]); it["id"] = f"{s}|{i}"
        it["answer"] = it["answer"] if isinstance(it["answer"], list) else [it["answer"]]
        fh.write(json.dumps({k: it[k] for k in ("id", "task", "context", "question", "answer_prefix", "answer", "max_new_tokens")}) + "\n")
print("total", len(pick))
