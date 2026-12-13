"""#150 step 2: frozen byte-priced reconstruction gate, scored out of fold on panel50.

D_a = mean of the 4 worst windows of d_aj = mean_t clip(nll_a - nll_k20, 0, 4); D_k20 = 0.
Per item choose argmin_a D_a + lam * MiB_a (ties -> fewer bytes). lam = the smallest value whose aggregate ratio on the
other 4 folds (fold = sha256(id) mod 5) reaches the calibration target; applied unchanged to the held-out fold.
"""
import hashlib, json, os, sys

R = os.path.expanduser("~/ivan_kvhack/sink/.runs")
ARMS = ["gm045", "gm078", "k20"]


def rows(p, key=lambda r: r["id"]):
    return {key(r): r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


probe = rows(f"{R}/p50/probe.jsonl")
runs = {a: rows(f"{R}/p50/{a}.jsonl") for a in ("gm045", "gm078")}
items = []
for k, pr in probe.items():
    s, i = k.split("|", 1)
    get = lambda name: rows(f"{R}/s1/{s}_{name}.jsonl").get(i) or rows(f"{R}/s2/{s}_{name}.jsonl").get(i)
    ident, k20 = get("identity"), get("k20_q4")
    sc = {"gm045": runs["gm045"][k]["score"], "gm078": runs["gm078"][k]["score"], "k20": k20["score"]}
    nb = {a: pr["arms"][a]["nbytes"] for a in ARMS}
    if nb["k20"] != k20["nbytes"]:
        print("k20 bytes differ", k, nb["k20"], k20["nbytes"])
    ref = pr["arms"]["k20"]["nll"]
    D = {}
    for a in ARMS:
        d = [sum(min(max(x - y, 0.0), 4.0) for x, y in zip(w, wr)) / len(w) for w, wr in zip(pr["arms"][a]["nll"], ref)]
        D[a] = sum(sorted(d)[-4:]) / 4 if d else 0.0
    fam = "MRCR" if s.startswith("mr") else ("RULER" if s.startswith("r") else "LB")
    fold = int(hashlib.sha256(k.encode()).hexdigest()[:8], 16) % 5
    items.append(dict(id=k, fam=fam, fold=fold, orig=pr["orig"], idsc=ident["score"], sc=sc, nb=nb, D=D))


def choose(it, lam):
    return min(ARMS, key=lambda a: (it["D"][a] + lam * it["nb"][a] / 2**20, it["nb"][a]))


def ratio(its, pick):
    return sum(i["orig"] for i in its) / sum(i["nb"][pick(i)] for i in its)


def calib(its, target):
    lo, hi = 0.0, 1.0
    while ratio(its, lambda i: choose(i, hi)) < target and hi < 1e6:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if ratio(its, lambda i: choose(i, mid)) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def report(name, picks):
    out = [name, f"{ratio(items, lambda i: picks[i['id']]):6.1f}x"]
    for fam in ("ALL", "RL", "RULER", "LB", "MRCR"):
        sel = [i for i in items if fam == "ALL" or i["fam"] == fam or (fam == "RL" and i["fam"] != "MRCR")]
        den = sum(i["idsc"] for i in sel)
        if den:
            out.append(f"{fam} {100 * sum(i['sc'][picks[i['id']]] for i in sel) / den:5.1f}")
    cnt = {a: sum(picks[i["id"]] == a for i in items) for a in ARMS}
    print("  ".join(out), cnt)


print(f"{len(items)} items")
for a in ARMS:
    report(f"fixed {a:5s}       ", {i["id"]: a for i in items})
for target in (133, 158):
    picks, lams = {}, []
    for f in range(5):
        tr = [i for i in items if i["fold"] != f]
        lam = calib(tr, target)
        lams.append(lam)
        for i in items:
            if i["fold"] == f:
                picks[i["id"]] = choose(i, lam)
    report(f"gate cal {target}x OOF ", picks)
    print("   lambdas", " ".join(f"{l:.3g}" for l in lams))
if "-v" in sys.argv:
    for i in sorted(items, key=lambda i: i["D"]["gm078"]):
        print(f"{i['id'][:40]:40s} {i['fam']:5s} D045 {i['D']['gm045']:.3f} D078 {i['D']['gm078']:.3f} "
              f"sc {i['sc']['gm045']:.2f}/{i['sc']['gm078']:.2f}/{i['sc']['k20']:.2f} id {i['idsc']:.2f}")
