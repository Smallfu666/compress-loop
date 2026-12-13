"""panel213: every labelled item of the #87 / #134 calibration sets, in one bench2 jsonl.
r2 / r3 = RULER (harness.load_items, lengths 4096 and 8192, 2 per task, skip 2 / 4); mrdev / mrval / mrtest = MRCR;
b2dev / b2val = LongBench, all <= 12k tokens. ids are "<set>|<item id>", the same as panel50 and screen144."""
import json, os, sys
sys.path.insert(0, os.path.expanduser("~/ivan_kvhack/sink/kvhack"))
import harness
D = os.path.expanduser("~/ivan_kvhack/sink/kvhack/data/sub4090")
rows = []
for s, skip in (("r2", 2), ("r3", 4)):
    for it in harness.load_items([4096, 8192], 2, "kvh", skip): rows.append((s, it))
for s in ["mrdev", "mrval", "mrtest", "b2dev", "b2val"]:
    for l in open(f"{D}/{s}-le12k.jsonl"): rows.append((s, json.loads(l)))
with open(f"{D}/panel213.jsonl", "w") as fh:
    for s, it in rows:
        it = dict(it); it["id"] = s + "|" + it["id"]
        it["answer"] = it["answer"] if isinstance(it["answer"], list) else [it["answer"]]
        fh.write(json.dumps({k: it[k] for k in ("id", "task", "context", "question", "answer_prefix", "answer", "max_new_tokens")}) + "\n")
print("total", len(rows))
