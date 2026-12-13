"""Confirmation only. Use this file after the 96-row candidate and both artifacts are frozen."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
import transformers

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import REV,harness,bench2
from notes.p36.transfer import actual_length
from notes.p82.replay import ROOT,OUT,complete,files

AUDIT = "p95-stage"
CODE = "9bf1a185f23ade56b84573e3a236b0bf49a7751dc21837cfe19596912404fe79"
FIXED = "0b5a70c07c101f3cf291f96c03732d7eda481f1b24e47247dc6b2255dac189d0"


def panel(tok,meta):
    ids,contexts = set(),set()
    for name in meta["items"]:
        rows = json.loads((ROOT/name/"out/summary.json").read_text())
        ids.update(rows["ids"])
        contexts.update(rows["contexts"])
    assert len(ids)==len(contexts)==96
    def select(name,data,count):
        # Stable shuffle by task and context digest before either model is run.
        groups = {}
        for item in data:
            digest = hashlib.sha256(item["context"].encode()).hexdigest()
            key = hashlib.sha256(("dec13-confirmation-v1/"+digest).encode()).hexdigest()
            groups.setdefault(item["task"],[]).append((key,digest,item))
        ordered = sorted((i,key,digest,item) for group in groups.values()
                         for i,(key,digest,item) in enumerate(sorted(group,key=lambda x:x[0])))
        picked = []
        for _,_,digest,item in ordered:
            ident = harness.item_identity(item)
            if ident in ids or digest in contexts:
                continue
            n = actual_length(tok,item)
            if not 4096<=n<=16384:
                continue
            picked.append((name,item,n,ident,digest))
            ids.add(ident)
            contexts.add(digest)
            if len(picked)==count:
                return picked
        raise ValueError("not enough unused prefixes in "+name)
    selected = select("ruler",harness.load_items([4096,8192,16384],2,"kvh",113),12)
    sources = {}
    for name,key,amount in (("lb","bench2",12),("mrcr","mrcr",6)):
        source = Path(os.environ["SB_DATA2"])/key/(key+"-test.jsonl")
        sources[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        selected += select(name,bench2.load_items(source,"test"),amount)
    assert len(selected)==30 and len(ids)==len(contexts)==126
    return selected,sources


def main():
    tick = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    folder = ROOT/AUDIT/"out"
    complete(folder)
    meta = json.loads((folder/"fallback.json").read_text())
    assert not meta["passed"] and meta["independently_rechecked"] and meta["P"]>=94.11764 and meta["score"]==48 and meta["ratio"]>200 and meta["count"]==96
    assert meta["check"]["independent"] and meta["check"]["verified_lengths"]==[4096,16384]
    pack = folder/"candidate"
    hashes = files(pack,CODE,FIXED)
    assert all(meta[k]==v for k,v in hashes.items())
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    data,sources = panel(tok,meta)
    ids = hashlib.sha256("\n".join(it[3] for it in data).encode()).hexdigest()
    print("frozen",ids,sources,flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    paths = ("solutions/identity.py",str(pack/"compress.py"))
    runners = [(harness.load_solution(p,model,tok),harness.load_solution(p,None,None)) for p in paths]
    records = []
    for i,(domain,item,n,ident,context) in enumerate(data):
        scores = []
        for enc,dec in runners:
            torch.cuda.reset_peak_memory_stats()
            result = harness.run_item(model,tok,enc,dec,item)
            harness.check_hooks(model)
            assert [p._version for p in model.parameters()]==versions
            assert result["n"]==n and result["orig"]==147456*n and result["nbytes"]>0
            assert result["score"]==harness.score(result["pred"],item["answer"],item["task"])
            assert harness.item_identity(item)==ident
            scores.append(result["score"])
        peak = torch.cuda.max_memory_allocated()/2**30
        assert result["nbytes"]<=2*result["orig"]
        records.append(dict(domain=domain,full=scores[0],candidate=scores[1],raw=result["orig"],
                            wire=result["nbytes"],peak=peak,elapsed=result["t_total"]))
        print("complete",i+1,flush=True)
    def total(rows):
        def summed(key):
            return math.fsum(x[key] for x in rows)
        full,s = summed("full"),summed("candidate")
        raw,wire = int(summed("raw")),int(summed("wire"))
        return dict(n=len(rows),full=full,candidate=s,P=100*s/full if full else None,raw=raw,wire=wire,
                    ratio=raw/wire,worst=max(x["elapsed"] for x in rows),peak=max(x["peak"] for x in rows))
    report = dict(all=total(records),domains={d:total([x for x in records if x["domain"]==d])
                                             for d in ("ruler","lb","mrcr")})
    report.update(sources=sources,hashes=hashes,ids=ids,seconds=time.monotonic()-tick,
                  gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__)
    (OUT/"confirmation.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report,flush=True)


if __name__=="__main__":
    main()
