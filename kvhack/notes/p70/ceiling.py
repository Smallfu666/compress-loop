"""A non-deployable aggregate ceiling on disjoint public validation cases. No per-item outputs."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness,REV
from notes.p64.replay import OUT,ROOT,complete,files,SRC,CODE,ASSET,SETS
from notes.p64.audit import loadjob

CANDIDATES = {
    "p61-r":("p61-refit","70044a76fd217cec2c9a0ae047d52566eeb28d939449c28c23f5b4dd676e0154","2e4462afd15cb984588de4670397220df4ea16c4fd00b72c5f058ed703ac4518"),
    "p63-":("p63-fit","da1fe62c8407ff732f10ab35ad1cb3f829a4f8d309de130f5686ef32ed8d3444","befe6a56f1bb1919462671524c46a97a50dae86c5c0b0d8b56e20322dee42148"),
    "p64-":("p64-fit","a862469335b9e81f430785644739d090f8ac40e878271fdfd74f3085cb7ecee4","b7d80e17e7d41adf6e6a5a92f2b4f7a604da0837bfa1c024cbefebfcc35ee888"),
}


def get(prefix,tok):
    source,code,asset = CANDIDATES[prefix]
    hashes = dict(control=files(SRC,CODE,ASSET),corrected=files(ROOT/source/"kvhack/corrected",code,asset))
    audit = ROOT/(prefix+"audit")/"out"
    complete(audit)
    known = json.loads((audit/"audit.json").read_text())
    assert known["code"]==code and known["assets"]==asset and known["count"]==96
    assert known["check"]["independent"] and known["check"]["verified_lengths"]==[4096,16384]
    tags = dict(SETS)
    if prefix=="p61-r":
        tags.pop("reading")
        tags.update(docs0=("docs0",),docs1=("docs1",))
    ids,contexts,rows = set(),set(),{}
    for name,panels in tags.items():
        tag = prefix+name
        m,batch = loadjob(tag,panels,tok,hashes)
        assert m["items"]==known["items"][tag]
        ids.update(m["ids"])
        contexts.update(m["contexts"])
        for _,g in batch:
            rows[g["full"]["item_hash"]] = g
    assert len(ids)==len(rows)==len(contexts)==96
    assert sum(g["corrected"]["score"] for g in rows.values())==known["score"]
    return rows


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    runs = [get(p,tok) for p in CANDIDATES]
    assert runs[0].keys()==runs[1].keys()==runs[2].keys()
    domains = dict(ruler=[],lb=[],mrcr=[])
    for uid,ref in runs[0].items():
        arms = [d[uid] for d in runs]
        assert all(g[k]["pred"]==ref[k]["pred"] and g[k]["score"]==ref[k]["score"]
                   for g in arms for k in ("full","control"))
        assert all(g["corrected"]["nbytes"]==ref["control"]["nbytes"] for g in arms)
        shard = ref["full"]["shard"]
        scores = [ref["full"]["score"],ref["control"]["score"]]+[g["corrected"]["score"] for g in arms]
        domains[shard if shard in ("lb","mrcr") else "ruler"].append(scores)
    def limits(rows):
        full = sum(r[0] for r in rows)
        cap = sum(max(r[1:]) for r in rows)
        return dict(count=len(rows),full=full,sums=[sum(r[j] for r in rows) for j in range(1,5)],
                    disputed=sum(len(set(r[1:]))>1 for r in rows),
                    losses_all=sum(max(r[1:])<r[0] for r in rows),
                    gains_any=sum(max(r[1:])>r[0] for r in rows),union=cap,ceiling=100*cap/full)
    result = {k:limits(rows) for k,rows in domains.items()}
    result["overall"] = limits(sum(domains.values(),[]))
    result.update(seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),diagnostic_only=True,
                  ids=hashlib.sha256("\n".join(sorted(runs[0])).encode()).hexdigest())
    (OUT/"ceiling.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result,flush=True)


if __name__=="__main__":
    main()
