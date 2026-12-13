"""Paired screen with all integrity checks, packing and aggregation in the assigned GPU job."""
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import torch
import transformers

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import harness
from tools import bench2

REV="b968826d9c46dd6066d109eabc6255188de91218"
BASE="ff5c012e66c34e48c564992327f8a2c4320e790848234c2ca7f33757b8db69b3"
ASSET="190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8"
PANELS={
    "primary":((1,9,15,23),(2,18),(3,15)),
    "confirm":((3,7,11,13,17,21),(6,14),(9,21)),
}


def items(panel):
    ruler,mrcr,lb=PANELS[panel]
    todo=[]
    for n in (4096,8192,16384):
        rows=harness.load_items([n],2,"kvh",2)
        assert len(rows)==26
        todo.extend((f"r{n//1024}",rows[i]) for i in ruler)
    for name,file,subset in (("mrcr","mrcr/mrcr-dev.jsonl",mrcr),("lb","bench2/bench2-dev.jsonl",lb)):
        rows=bench2.load_items(Path(os.environ["SB_DATA2"])/file,"dev")
        todo.extend((name,rows[i]) for i in subset)
    return todo


def validate(root,out):
    src=root/"compress.py"
    code=src.read_bytes()
    asset=(root/"assets.pt").read_bytes()
    tree=ast.parse(code)
    compile(tree,"compress.py","exec")
    assert len(code)<=1<<20 and len(asset)<=100<<20
    assert any(isinstance(node,ast.ClassDef) and node.name=="KVCompressor" for node in tree.body)
    allowed=set(sys.stdlib_module_names)|{"torch","transformers","numpy","triton","tokenizers","safetensors","accelerate","huggingface_hub"}
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            assert all(alias.name.split(".")[0] in allowed for alias in node.names)
        if isinstance(node,ast.ImportFrom):
            assert node.level==0 and node.module.split(".")[0] in allowed
    digest=hashlib.sha256(code).hexdigest()
    assert hashlib.sha256(asset).hexdigest()==ASSET
    if root.name=="control":
        assert digest==BASE
    else:
        shutil.copyfile(src,out/"compress.py")
    return dict(code=digest,assets=ASSET,code_bytes=len(code),asset_bytes=len(asset))


def aggregate(rows,arms):
    def summarize(lst):
        total=lambda k:math.fsum(r[k] for r in lst)
        return dict(count=len(lst),score=total("score"),raw=int(total("orig")),wire=int(total("nbytes")),
                    ratio=total("orig")/total("nbytes"),slowest=max(r["t_total"] for r in lst),
                    codec=max(r["t_compress"]+r["t_decompress"] for r in lst),
                    peak=max(r["peak_gb"] for r in lst),rates=sorted({round(r["kept_frac"],2) for r in lst}))
    groups={"all":rows,"in_range":[g for g in rows if 4096<=g["full"]["n"]<=16384]}
    for shard in ("r4","r8","r16","mrcr","lb"):
        groups[shard]=[g for g in rows if g["full"]["shard"]==shard]
    report={}
    for name,data in groups.items():
        if not data:continue
        r={a:summarize([g[a] for g in data]) for a in arms}
        for a in arms:
            r[a]["P"]=100*r[a]["score"]/r["full"]["score"] if r["full"]["score"] else None
            r[a]["loss_vs_control"]=sum(g[a]["score"]<g["control"]["score"] for g in data)
            r[a]["gain_vs_control"]=sum(g[a]["score"]>g["control"]["score"] for g in data)
            r[a]["text_changes"]=sum(g[a]["pred"]!=g["control"]["pred"] for g in data)
        report[name]=r
    return report


def main(panel):
    start=time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    out=Path("../out")
    print(torch.__version__,transformers.__version__,torch.cuda.get_device_name(),flush=True)
    paths={"full":"solutions/identity.py","control":"control/compress.py","route":"candidate/compress.py"}
    hashes={a:validate(Path(p).parent,out) for a,p in paths.items() if a!="full"}
    (out/"hashes.json").write_text(json.dumps(hashes,indent=2))
    print(hashes,flush=True)
    todo=items(panel)
    ids=[harness.item_identity(it) for _,it in todo]
    assert len(set(ids))==len(ids)
    assert set(ids).isdisjoint(harness.item_identity(it) for _,it in items("primary" if panel=="confirm" else "confirm"))
    digest=hashlib.sha256("\n".join(ids).encode()).hexdigest()
    print("item digest",digest,flush=True)
    tok=harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model=harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,dtype=torch.bfloat16,
                        attn_implementation="kvh",device_map="cuda",local_files_only=True).eval()
    assert (getattr(model.config,"_commit_hash",None) or REV)==REV
    enc={a:harness.load_solution(p,model,tok) for a,p in paths.items()}
    dec={a:harness.load_solution(p,None,None) for a,p in paths.items()}
    versions=[p._version for p in model.parameters()]
    rows=[]
    with open(out/"pairs.jsonl","x") as f:
        for shard,it in todo:
            group={}
            for a in paths:
                torch.cuda.reset_peak_memory_stats()
                r=harness.run_item(model,tok,enc[a],dec[a],it)
                harness.check_hooks(model)
                assert [p._version for p in model.parameters()]==versions
                assert r["orig"]==147456*r["n"] and r["nbytes"]>0
                assert not getattr(enc[a],"seen",{})
                r.update(item_hash=harness.item_identity(it),shard=shard,protocol=f"{harness.PROTOCOL}:model={harness.MODEL}@{REV}",
                         peak_gb=torch.cuda.max_memory_allocated()/2**30)
                group[a]=r
            for k in ("item_hash","n","orig","answer","protocol","id"):
                assert all(r[k]==group["full"][k] for r in group.values())
            rows.append(group)
            print(json.dumps(group,allow_nan=False),file=f,flush=True)
            print(shard,group["full"]["n"],[r["score"] for r in group.values()],
                  group["route"]["kept_frac"],round(group["route"]["t_total"],3),flush=True)
    rep=aggregate(rows,paths)
    r=rep["all"]["route"]
    c=rep["all"]["control"]
    passed=r["P"] is not None and r["P"]>=95 and r["ratio"]>c["ratio"] and len(r["rates"])>1 and r["slowest"]<60
    summary=dict(panel=panel,items=digest,report=rep,passed=passed,seconds=time.monotonic()-start)
    print(json.dumps(summary),flush=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__":
    main(sys.argv[1])
