"""Validate all 96 disjoint contexts and run contest aggregation on the compute node."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import torch
import transformers

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import REV,harness
from notes.p56.audit import combine
from notes.p61.replay import (PACK,OUT,ROOT,SRC,CODE,ASSET,SETS,complete,reference,digest,verify,files)

JOBS = {"p61-rtasks":SETS["tasks"],"p61-rtalk":SETS["talk"],
        "p61-rdocs0":("docs0",),"p61-rdocs1":("docs1",)}


def loadjob(tag,panels,tok,hashes):
    folder = ROOT/tag/"out"
    complete(folder)
    info = json.loads((folder/"summary.json").read_text())
    assert info["hashes"]==hashes
    assert info["torch"]==torch.__version__ and info["transformers"]==transformers.__version__
    assert info["torch"].startswith("2.11.0") and info["transformers"]=="4.57.6"
    rows = [json.loads(line) for line in (folder/"pairs.jsonl").read_text().splitlines()]
    todo = [(panel,*item) for panel in panels for item in reference(panel,tok,hashes["control"])]
    assert len(rows)==len(todo)==len(info["ids"])==len(info["contexts"])
    assert hashlib.sha256("\n".join(info["ids"]).encode()).hexdigest()==info["items"]
    for i,((panel,shard,it,n,expected),group) in enumerate(zip(todo,rows)):
        assert info["ids"][i]==harness.item_identity(it)
        assert info["contexts"][i]==hashlib.sha256(it["context"].encode()).hexdigest()
        assert set(group)=={"full","control","corrected"}
        for arm,row in group.items():
            verify(row,shard,it,n)
            if arm!="corrected":
                assert row["score"]==expected[arm]["score"] and row["pred"]==expected[arm]["pred"]
                assert row["nbytes"]==expected[arm]["nbytes"]
        assert group["corrected"]["nbytes"]==group["control"]["nbytes"]
        assert group["corrected"].get("panel",panel)==panel
    totals = combine(rows)
    for k in ("raw","wire","score","P","ratio","count"):
        assert totals[k]==info["report"]["all"]["corrected"][k]
    return info,[(record[0],g) for record,g in zip(todo,rows)]


def pool(rows):
    m = combine(rows)
    m["control"] = math.fsum(g["control"]["score"] for g in rows)
    if all("custom" in g["full"] for g in rows):
        m["aux"] = {k:math.fsum(g[k]["custom"] for g in rows) for k in rows[0]}
    return m


def main():
    assert harness.PROTOCOL=="agnostic:mask=normal"
    hashes = dict(control=files(SRC,CODE,ASSET),corrected=digest())
    check = json.loads(Path("roundtrip.json").read_text())
    assert check["hashes"]==hashes["corrected"] and check["verified_lengths"]==[4096,16384] and check["independent"]
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    items,ids,ctx,rows = {},set(),set(),[]
    for tag,panels in JOBS.items():
        meta,batch = loadjob(tag,panels,tok,hashes)
        rows.extend(batch)
        items[tag] = meta["items"]
        ids.update(meta["ids"])
        ctx.update(meta["contexts"])
    assert len(ids)==len(ctx)==len(rows)==96
    def select(names):
        return pool([g for p,g in rows if p in names])
    allrows = pool([g for p,g in rows])
    domains = dict(ruler=select(("pilot","confirm")),lb=select(("lb","docs0","docs1")),mrcr=select(SETS["talk"]))
    assert [m["count"] for m in domains.values()]==[33,39,24]
    extra = select(("docs0","docs1","dialog0","dialog1","dialog2"))
    assert extra["count"]==44
    nonpilot = pool([g for p,g in rows if p!="pilot"])
    bypanel = {p:select((p,)) for ps in JOBS.values() for p in ps}
    result = dict(**hashes["corrected"],**allrows,domains=domains,panels=bypanel,nonpilot=nonpilot,
                  fresh=extra,items=items,check=check,passed=False)
    # Every item contributes to the contest-style pooled score. Keep domain variance visible.
    passed = (allrows["P"] is not None and allrows["P"]>=95 and allrows["ratio"]>200
              and allrows["peak"]<=29 and allrows["worst"]<60)
    result["passed"] = passed
    print("overall",allrows,flush=True)
    print("extra",extra,"nonpilot",nonpilot,flush=True)
    print("domains",domains,flush=True)
    (OUT/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    if not passed:
        return
    dest = OUT/"candidate"
    dest.mkdir()
    for file in ("compress.py","assets.pt"):
        shutil.copyfile(PACK/file,dest/file)
    assert files(dest,result["code"],result["assets"])==hashes["corrected"]
    (OUT/"verified.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
