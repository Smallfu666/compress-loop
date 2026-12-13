"""Run one newly frozen decoder per item and recheck both archived reference generations."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
import transformers

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import REV,aggregate,bench2,harness
from notes.p58.panels import panel_items,ROOT
from notes.p60.basis import SRC,CODE,ASSET,control
from notes.p92.fit import build

OUT = Path("../out")
SOURCE = "p92-fit"
PACK = ROOT/SOURCE/"kvhack/corrected"
NEW = "ecdb9a87762e47eae142aee4edf54b123895f7e7e2d509c59cfb30d8eb89a643"
FIXED = "0b5a70c07c101f3cf291f96c03732d7eda481f1b24e47247dc6b2255dac189d0"
SETS = dict(tasks=("pilot","confirm","lb"),talk=("mrcr","dialog0","dialog1","dialog2"),
            reading=("docs0","docs1"))


def files(pack,code,assets):
    blob = (pack/"compress.py").read_bytes()
    fixed = (pack/"assets.pt").read_bytes()
    assert 0<len(blob)<=1<<20 and 0<len(fixed)<=100<<20
    assert hashlib.sha256(blob).hexdigest()==code and hashlib.sha256(fixed).hexdigest()==assets
    tree = ast.parse(blob)
    compile(tree,"compress.py","exec")
    assert all(isinstance(node,ast.Import) and all(a.name in ("torch","os","math","transformers") for a in node.names)
               for node in ast.walk(tree) if isinstance(node,(ast.Import,ast.ImportFrom)))
    assert any(isinstance(node,ast.ClassDef) and node.name=="KVCompressor" for node in tree.body)
    return dict(code=code,assets=assets,code_bytes=len(blob),asset_bytes=len(fixed))


def complete(folder):
    assert all((folder/f).read_text().strip()=="0" for f in ("inner_rc.txt","rc.txt"))


def digest():
    folder = ROOT/SOURCE/"out"
    complete(folder)
    fit = json.loads((folder/"fit.json").read_text())
    # Explicit secondary study of the disagreement between the failed KL screen and retained spans.
    assert fit["passed"] is False and fit["corpus"]=="b305619c3264c6eb779e4386f98a80eb7d0cb47764b27cf1e181e8e66bf01303"
    assert fit["hashes"]==files(PACK,NEW,FIXED) and fit["peak"]<=29 and fit["worst"]<60
    assert all(d["selected"]["spans"]>=max(d["static"]["spans"],d["adaptive"]["spans"])
               and d["selected"]["ratio"]>200 and min(d["chosen"])>0 for d in fit["report"].values())
    print("Secondary generation evaluation. Original KL calibration failed.",flush=True)
    assert (PACK/"compress.py").read_bytes()==build()
    return fit["hashes"]


def verify(row,shard,it,n):
    assert row["item_hash"]==harness.item_identity(it) and row["shard"]==shard
    assert row["id"]==it["id"] and row["n"]==n and row["task"]==it["task"]
    assert row["orig"]==147456*n and row["nbytes"]>0 and row["kept_frac"]==1
    assert row["answer"]==list(it["answer"]) and row["score"]==harness.score(row["pred"],it["answer"],it["task"])
    if shard in ("lb","mrcr"):
        assert row["custom"]==aux(row,shard,it)
    assert row["peak_gb"]>0 and row["t_total"]>0 and 4096<=n<=16384


def aux(row,shard,it):
    if shard=="mrcr":
        return bench2.mrcr_score(row["pred"],it["answer"],it.get("random_string_to_prepend",""))
    return bench2.score_row(row["pred"],it["answer"])["token_f1"]


def reference(panel,tok,baseline):
    folder = ROOT/("p58-"+panel)/"out"
    complete(folder)
    meta = json.loads((folder/"summary.json").read_text())
    assert meta["hashes"]["corrected"]==baseline and meta["panel"]==panel
    assert meta["torch"]==torch.__version__ and meta["transformers"]==transformers.__version__
    old = [json.loads(s) for s in (folder/"pairs.jsonl").read_text().splitlines()]
    todo = panel_items(panel,tok)
    assert len(old)==len(todo)==len(meta["ids"])==len(meta["contexts"])
    assert hashlib.sha256("\n".join(meta["ids"]).encode()).hexdigest()==meta["items"]
    for i,((shard,it,n),saved) in enumerate(zip(todo,old)):
        assert meta["ids"][i]==harness.item_identity(it)
        assert meta["contexts"][i]==hashlib.sha256(it["context"].encode()).hexdigest()
        group = dict(full=saved["full"],control=saved["corrected"])
        for r in group.values():
            verify(r,shard,it,n)
        yield shard,it,n,group


def main(name):
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal" and control(593)==(SRC/"compress.py").read_bytes()
    hashes = dict(control=files(SRC,CODE,ASSET),corrected=digest())
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    todo = [(panel,*item) for panel in SETS[name] for item in reference(panel,tok,hashes["control"])]
    ids = [harness.item_identity(it) for _,_,it,_,_ in todo]
    contexts = [hashlib.sha256(it["context"].encode()).hexdigest() for _,_,it,_,_ in todo]
    assert len(set(ids))==len(todo)==len(set(contexts))
    print("validated reference",len(todo),hashes,flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,dtype=torch.bfloat16,
        attn_implementation="kvh",device_map="cuda",local_files_only=True).eval()
    assert (getattr(model.config,"_commit_hash",None) or REV)==REV
    versions = [p._version for p in model.parameters()]
    enc = harness.load_solution(str(PACK/"compress.py"),model,tok)
    dec = harness.load_solution(str(PACK/"compress.py"),None,None)
    harness.check_hooks(model)
    rows = []
    with (OUT/"pairs.jsonl").open("x") as f:
        for i,(panel,shard,it,n,group) in enumerate(todo):
            torch.cuda.reset_peak_memory_stats()
            row = harness.run_item(model,tok,enc,dec,it)
            harness.check_hooks(model)
            assert [p._version for p in model.parameters()]==versions and not getattr(enc,"seen",{})
            row.update(item_hash=ids[i],shard=shard,panel=panel,peak_gb=torch.cuda.max_memory_allocated()/2**30)
            if shard in ("lb","mrcr"):
                row["custom"] = aux(row,shard,it)
            verify(row,shard,it,n)
            assert row["nbytes"]>0 and row["nbytes"]<=2*row["orig"]
            group["corrected"] = row
            rows.append(group)
            print(json.dumps(group,allow_nan=False),file=f,flush=True)
            print(panel,n,[r["score"] for r in group.values()],row["orig"]/row["nbytes"],flush=True)
    report = aggregate(rows,rows[0].keys())
    for shard in ("mrcr","lb"):
        if shard in report:
            for a in rows[0]:
                report[shard][a]["aux_sum"] = sum(r[a]["custom"] for r in rows if r[a]["shard"]==shard)
    for a,r in report["all"].items():
        r["loss_vs_full"] = sum(g[a]["score"]<g["full"]["score"] for g in rows)
        r["gain_vs_full"] = sum(g[a]["score"]>g["full"]["score"] for g in rows)
    result = report["all"]["corrected"]
    passed = (result["P"] is not None and result["P"]>=95 and result["ratio"]>200
              and result["peak"]<=29 and result["slowest"]<60)
    meta = dict(panel=name,ids=ids,contexts=contexts,items=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                hashes=hashes,report=report,passed=passed,gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,transformers=transformers.__version__,seconds=time.monotonic()-start)
    print(result,flush=True)
    (OUT/"summary.json").write_text(json.dumps(meta,indent=2,allow_nan=False))


if __name__=="__main__":
    main(sys.argv[1])
