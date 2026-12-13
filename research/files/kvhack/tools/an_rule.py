"""#154: score #150's post-hoc cheap-item rule (GM .045 if D045 < 0.20, else GM .078) on a panel's probe + arm runs.
Usage: python3 an_rule.py RUNDIR  (RUNDIR holds probe.jsonl, gm045.jsonl, gm078.jsonl). D as in an_gate.py."""
import json, os, sys
R = os.path.expanduser("~/ivan_kvhack/sink/.runs"); d = sys.argv[1]; TH = 0.20
rows = lambda p: {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}
probe, g45, g78 = rows(f"{d}/probe.jsonl"), rows(f"{d}/gm045.jsonl"), rows(f"{d}/gm078.jsonl")
its = []
for k, pr in probe.items():
    if k not in g45 or k not in g78: continue
    s, i = k.split("|", 1)
    ident = rows(f"{R}/s1/{s}_identity.jsonl").get(i) or rows(f"{R}/s2/{s}_identity.jsonl").get(i)
    ref = pr["arms"]["k20"]["nll"]
    dd = [sum(min(max(x - y, 0.0), 4.0) for x, y in zip(w, wr)) / len(w) for w, wr in zip(pr["arms"]["gm045"]["nll"], ref)]
    D = sum(sorted(dd)[-4:]) / 4 if dd else 0.0
    assert pr["arms"]["gm045"]["nbytes"] == g45[k]["nbytes"] and pr["arms"]["gm078"]["nbytes"] == g78[k]["nbytes"], k
    fam = "MRCR" if s.startswith("mr") else ("RULER" if s.startswith("r") else "LB")
    its.append(dict(id=k, fam=fam, D=D, idsc=ident["score"], orig=g78[k]["orig"], a={"gm045": g45[k], "gm078": g78[k]}))
pick = {"gm045": lambda i: "gm045", "gm078": lambda i: "gm078", "rule": lambda i: "gm045" if i["D"] < TH else "gm078"}
print(f"{len(its)} items; rule picks gm045 on {sum(i['D'] < TH for i in its)}")
res = {}
for name, f in pick.items():
    out = [f"{name:6s}", f"{sum(i['orig'] for i in its) / sum(i['a'][f(i)]['nbytes'] for i in its):7.2f}x"]
    for fam in ("RL", "RULER", "LB", "MRCR"):
        sel = [i for i in its if i["fam"] == fam or (fam == "RL" and i["fam"] != "MRCR")]
        den = sum(i["idsc"] for i in sel)
        if den:
            p = 100 * sum(i["a"][f(i)]["score"] for i in sel) / den
            out.append(f"{fam} {p:6.2f}"); res[(name, fam)] = (p, 100 / den)
    res[name] = sum(i["orig"] for i in its) / sum(i["a"][f(i)]["nbytes"] for i in its)
    print("  ".join(out))
p_r, ie = res[("rule", "RL")]; p_g, _ = res[("gm078", "RL")]
gain = res["rule"] / res["gm078"] - 1
print(f"1 item-equivalent (RL) = {ie:.2f} P; rule P_RL - gm078 P_RL = {p_r - p_g:+.2f}; ratio gain {100 * gain:+.2f} %")
print("CONFIRMED" if p_r >= p_g - ie and gain >= 0.02 else "NOT CONFIRMED")
if "-v" in sys.argv:
    for i in sorted(its, key=lambda i: i["D"]):
        print(f"{i['id'][:48]:48s} {i['fam']:5s} D045 {i['D']:.3f} sc45 {i['a']['gm045']['score']:.2f} sc78 {i['a']['gm078']['score']:.2f} id {i['idsc']:.2f}")
