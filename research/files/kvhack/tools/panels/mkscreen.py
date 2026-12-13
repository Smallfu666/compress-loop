"""#144 screen: every z16 loss vs k20 plus 12 controls per family solved by both, chosen by sha256(id) order."""
import hashlib, json, os, sys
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
loss, ctrl = [], {"RULER": [], "MRCR": [], "LB": []}
for (s, i), it in src.items():
    A = ld("s1", s, "k20_q4").get(i) or ld("s2", s, "k20_q4").get(i); Z = ld("s3", s, "z16").get(i)
    if not A or not Z: continue
    if sc(A) >= .999 and sc(Z) < .999: loss.append((s, i))
    elif sc(A) >= .999 and sc(Z) >= .999: ctrl[fam(s)].append((s, i))
pick = list(loss)
for f, v in ctrl.items(): pick += sorted(v, key=lambda x: hashlib.sha256(f"{x[0]}|{x[1]}".encode()).hexdigest())[:12]
with open(f"{D}/screen144.jsonl", "w") as fh:
    for s, i in pick:
        it = dict(src[(s, i)]); it["id"] = f"{s}|{i}"
        it["answer"] = it["answer"] if isinstance(it["answer"], list) else [it["answer"]]
        fh.write(json.dumps({k: it[k] for k in ("id", "task", "context", "question", "answer_prefix", "answer", "max_new_tokens")}) + "\n")
print("losses", len(loss), loss); print("controls", {f: min(12, len(v)) for f, v in ctrl.items()}, "total", len(pick))
