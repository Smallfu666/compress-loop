"""panel30b: a 30-item panel disjoint from panel50, for confirming #150's post-hoc cheap-item rule (#154).
Same builder as mkpanel.py (identity score > 0, k20_q4 run present, round-robin over sub-tasks in each (family, length)
cell, sha256(id) order; no outcome other than the identity score is read), minus every panel50 id. b2test is added to the
LongBench sources. The MRCR pool is exhausted (no non-panel50 MRCR item has identity substring score > 0), so the panel is
RULER + LongBench in panel50's RULER : LongBench proportion (24 : 13 -> 19 : 11)."""
import hashlib, json, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.expanduser("~/ivan_kvhack/sink/kvhack"))
import harness
R = os.path.expanduser("~/ivan_kvhack/sink/.runs"); D = os.path.expanduser("~/ivan_kvhack/sink/kvhack/data/sub4090")
P50 = {json.loads(l)["id"] for l in open(f"{D}/panel50.jsonl")}
def ld(d, s, a):
    p = f"{R}/{d}/{s}_{a}.jsonl"
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}
def sc(r):
    a = r["answer"] if isinstance(r["answer"], list) else [r["answer"]]
    return sum(str(x).lower() in (r.get("pred") or "").lower() for x in a) / len(a)
src = {}
for s, skip in (("r2", 2), ("r3", 4)):
    for it in harness.load_items([4096, 8192], 2, "kvh", skip): src[(s, it["id"])] = it
for s in ["mrdev", "mrval", "mrtest", "b2dev", "b2val", "b2test"]:
    for l in open(f"{D}/{s}-le12k.jsonl"):
        r = json.loads(l); src[(s, r["id"])] = r
fam = lambda s: "RULER" if s[0] == "r" else ("MRCR" if s.startswith("mr") else "LB")
cells = defaultdict(lambda: defaultdict(list))
for (s, i), it in src.items():
    if f"{s}|{i}" in P50: continue
    I = ld("s1", s, "identity").get(i) or ld("s2", s, "identity").get(i)
    A = ld("s1", s, "k20_q4").get(i) or ld("s2", s, "k20_q4").get(i)
    if not I or not A or sc(I) <= 0: continue
    cells[(fam(s), "long" if A["n"] >= 6000 else "short")][it["task"]].append((s, i))
for k in sorted(cells): print(k, {t: len(v) for t, v in cells[k].items()})
Q = {("RULER", "short"): 5, ("RULER", "long"): 14, ("LB", "short"): 2, ("LB", "long"): 9}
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
assert not {f"{s}|{i}" for s, i in pick} & P50
with open(f"{D}/panel30b.jsonl", "w") as fh:
    for s, i in pick:
        it = dict(src[(s, i)]); it["id"] = f"{s}|{i}"
        it["answer"] = it["answer"] if isinstance(it["answer"], list) else [it["answer"]]
        fh.write(json.dumps({k: it[k] for k in ("id", "task", "context", "question", "answer_prefix", "answer", "max_new_tokens")}) + "\n")
print("total", len(pick))
