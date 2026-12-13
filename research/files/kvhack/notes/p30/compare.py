"""Run one paired generation panel and aggregate all diagnostics inside the NCHC job."""
import hashlib, json, sys, time
from pathlib import Path
import torch, transformers
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness, bench2, REV, items, validate, aggregate

def main(panel,arms):
    start=time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    out=Path("../out")
    print(torch.__version__,transformers.__version__,torch.cuda.get_device_name(),flush=True)
    paths={"full":"solutions/identity.py","control":"control/compress.py"}
    paths.update({a:f"{a}/compress.py" for a in arms})
    hashes={}
    for arm,path in paths.items():
        if arm=="full":continue
        dest=out/arm
        dest.mkdir()
        hashes[arm]=validate(Path(path).parent,dest)
    assert len({v["code"] for v in hashes.values()})==len(hashes)
    (out/"hashes.json").write_text(json.dumps(hashes,indent=2))
    todo=items(panel)
    ids=[harness.item_identity(it) for _,it in todo]
    assert len(set(ids))==len(ids)
    assert set(ids).isdisjoint(harness.item_identity(it) for _,it in items("confirm" if panel=="primary" else "primary"))
    digest=hashlib.sha256("\n".join(ids).encode()).hexdigest()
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
                r.update(item_hash=harness.item_identity(it),shard=shard,peak_gb=torch.cuda.max_memory_allocated()/2**30)
                if shard=="mrcr":
                    r["custom"]=bench2.mrcr_score(r["pred"],it["answer"],it.get("random_string_to_prepend",""))
                elif shard=="lb":
                    r["custom"]=bench2.score_row(r["pred"],it["answer"])["token_f1"]
                group[a]=r
            for k in ("item_hash","n","orig","answer","id"):
                assert all(r[k]==group["full"][k] for r in group.values())
            rows.append(group)
            print(json.dumps(group,allow_nan=False),file=f,flush=True)
            print(shard,group["full"]["n"],[r["score"] for r in group.values()],flush=True)
    report=aggregate(rows,paths)
    for shard in ("mrcr","lb"):
        for a in paths:
            report[shard][a]["aux_sum"]=sum(g[a]["custom"] for g in rows if g[a]["shard"]==shard)
    summary=dict(panel=panel,items=digest,gpu=torch.cuda.get_device_name(),report=report,seconds=time.monotonic()-start)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    for subset in ("all","in_range","mrcr","lb"):
        for a,r in report[subset].items():
            print(subset,a,"score P ratio worst peak losses gains changed aux",
                *(r.get(k) for k in ("score","P","ratio","slowest","peak","loss_vs_control","gain_vs_control","text_changes","aux_sum")))
    print("elapsed",summary["seconds"],flush=True)

if __name__=="__main__":
    main(sys.argv[1],sys.argv[2:])
