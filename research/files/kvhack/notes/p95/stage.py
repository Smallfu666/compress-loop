"""Independent re-audit of the exact primary files. The original performance gate is immutable."""
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p82 import audit
from notes.p82.replay import ROOT,OUT,PACK,NEW,FIXED,complete,files

REFERENCE = {
    82:NEW,
    85:"ab7537fc1d164a5e4b9998d0f0f5b4f9e1d7483eaa67cf4e6a1b76fc1ded89c1",
    86:"d50732ff1ee76039771a54b54548eaf1a122851afef82b862aef99e55572f2e1",
    88:"743080b2cf9b21eb726b96cdf69fb55616f81aaa0501ea57a696e9e1a6290d91",
    91:"5052ad4e72da32b1deebb1a52f5b08db10016d704fc6f9bffbe250ef9a558af8",
}


def report(i):
    folder = ROOT/f"p{i}-audit"/"out"
    complete(folder)
    record = json.loads((folder/"audit.json").read_text())
    assert record["code"]==REFERENCE[i] and record["assets"]==FIXED
    assert record["count"]==96 and record["full"]==51 and record["raw"]==148610285568
    assert record["ratio"]==record["raw"]/record["wire"] and record["ratio"]>200
    assert abs(record["P"]-100*record["score"]/record["full"])<1e-9
    assert record["peak"]<=29 and record["worst"]<60
    assert record["check"]["independent"] and record["check"]["verified_lengths"]==[4096,16384]
    assert record["passed"]==(record["P"]>=95)
    return record


def main():
    refs = {i:report(i) for i in REFERENCE}
    assert all(sorted(m["items"].values())==sorted(refs[82]["items"].values()) for m in refs.values())
    choice = max(refs,key=lambda i:(refs[i]["P"],refs[i]["ratio"]))
    assert choice==82
    audit.main()
    m = json.loads((OUT/"audit.json").read_text())
    old = refs[choice]
    assert {k:v for k,v in m.items() if k!="check"}=={k:v for k,v in old.items() if k!="check"}
    def identity(row):
        return [(v["n"],v["wire"],v["decoded"]) for v in row["check"]["records"]]
    assert identity(m)==identity(old) and len(identity(m))==2
    assert not m["passed"] and m["P"]<95 and m["score"]==48
    dest = OUT/"candidate"
    dest.mkdir()
    for name in ("compress.py","assets.pt"):
        shutil.copyfile(PACK/name,dest/name)
    assert all(m[k]==v for k,v in files(dest,NEW,FIXED).items())
    assert {f.name for f in dest.iterdir()}=={"compress.py","assets.pt"}
    text = Path(os.environ["SB_DATA2"])
    available = {x:(text/x/f"{x}-test.jsonl").is_file() for x in ("bench2","mrcr")}
    m.update(independently_rechecked=True,selection="highest-P-then-ratio",provisional=True,
             reference={i:[r["score"],r["P"],r["ratio"]] for i,r in refs.items()},test_files=available)
    (OUT/"fallback.json").write_text(json.dumps(m,indent=2,allow_nan=False))
    print("ranked",m["reference"],"test_files",available,flush=True)


if __name__=="__main__":
    main()
