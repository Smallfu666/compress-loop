"""Recheck the four panels from saved rows and require fresh-process boundary evidence."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness
from notes.p56.fit import build

ROOT = Path.cwd().parents[1]
OUT = Path("../out")
PACK = ROOT/"p56-fit/kvhack/corrected"
CODE = "ba64b42b79c4cc22104371345e6e7b66402387b22d1c15362ba6ff8e93a138d0"
ASSET = "212ec0812821a90e420824ab9f9b004edaaba9bbd58ff8ebc3cf9fba69ac2d08"


def digest():
    blob = (PACK/"compress.py").read_bytes()
    fixed = (PACK/"assets.pt").read_bytes()
    assert 0 < len(blob) <= 1<<20 and 0 < len(fixed) <= 100<<20
    assert hashlib.sha256(blob).hexdigest() == CODE and blob == build()
    assert hashlib.sha256(fixed).hexdigest() == ASSET
    return dict(code=CODE, assets=ASSET, code_bytes=len(blob), asset_bytes=len(fixed))


def combine(groups):
    fm = math.fsum(r["full"]["score"] for r in groups)
    actual = [r["corrected"] for r in groups]
    raw, wire = (sum(r[k] for r in actual) for k in ("orig","nbytes"))
    score = math.fsum(r["score"] for r in actual)
    return dict(count=len(groups), full=fm, score=score, P=100*score/fm if fm else None, raw=raw, wire=wire,
                ratio=raw/wire, worst=max(r["t_total"] for r in actual),peak=max(r["peak_gb"] for r in actual),
                loss=sum(r["corrected"]["score"] < r["full"]["score"] for r in groups),
                gain=sum(r["corrected"]["score"] > r["full"]["score"] for r in groups))


def main():
    hashes = digest()
    cases, reports, panels = [], {}, {}
    identities, contexts = set(), set()
    for name in ("pilot","confirm","lb","mrcr"):
        folder = ROOT/("p56-"+name)/"out"
        assert all((folder/f).read_text().strip()=="0" for f in ("inner_rc.txt","rc.txt"))
        d = json.loads((folder/"summary.json").read_text())
        assert d["panel"]==name and d["hashes"]["corrected"]==hashes
        assert d["torch"].startswith("2.11.0") and d["transformers"]=="4.57.6"
        assert hashlib.sha256("\n".join(d["ids"]).encode()).hexdigest()==d["items"]
        groups = [json.loads(line) for line in (folder/"pairs.jsonl").read_text().splitlines()]
        assert len(groups)==len(d["ids"])==len(d["contexts"])==d["report"]["all"]["full"]["count"]
        for i,g in enumerate(groups):
            assert set(g)=={"full","control","corrected"}
            uid = d["ids"][i]
            ctx = d["contexts"][i]
            assert uid not in identities and ctx not in contexts
            identities.add(uid)
            contexts.add(ctx)
            for row in g.values():
                assert row["item_hash"]==uid and row["n"]==g["full"]["n"] and 4096<=row["n"]<=16384
                assert row["orig"]==147456*row["n"] and row["nbytes"]>0 and row["kept_frac"]==1
                assert row["answer"]==g["full"]["answer"] and row["task"]==g["full"]["task"]
                assert harness.score(row["pred"],row["answer"],row["task"])==row["score"]
                assert 0<row["t_total"] and 0<row["peak_gb"]
        t = combine(groups)
        for key in ("P","score","wire","ratio","raw","count"):
            assert t[key]==d["report"]["all"]["corrected"][key]
        if name in ("lb","mrcr"):
            t["aux"] = {a:math.fsum(g[a]["custom"] for g in groups) for a in groups[0]}
        panels[name] = t
        reports[name] = d["items"]
        cases.extend(groups)
    pooled = combine(cases)
    unseen = combine(cases[panels["pilot"]["count"]:])
    weak = [n for n,t in panels.items() if t["P"] is None or t["P"]<95]
    passed = not weak and all(t["P"] is not None and t["P"]>=95 and t["ratio"]>200 and t["peak"]<=29
                              and t["worst"]<60 for t in (unseen,pooled))
    result = dict(**hashes, **pooled, unseen=unseen, panels=panels, weak=weak, items=reports, passed=False)
    (OUT/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result,flush=True)
    if not passed:
        return
    check = json.loads(Path("roundtrip.json").read_text())
    assert check["hashes"]==hashes and check["verified_lengths"]==[4096,16384]
    assert check["independent"]
    result.update(passed=True, check=check)
    dest = OUT/"candidate"
    dest.mkdir()
    for file in ("compress.py","assets.pt"):
        shutil.copyfile(PACK/file,dest/file)
    (OUT/"verified.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
