"""End-to-end additive healing of the exact high-compression packet."""
import hashlib
import json
from pathlib import Path
import sys
import shutil
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import OUT,N,REV,harness,score
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p72 import ordinal as prompts
from notes.p72 import ordinal
from notes.p75 import facts
from notes.p82.fit import build as allocator
from notes.p82.replay import PACK as SRC,NEW as CODE,FIXED,complete,files,digest
from notes.p101.replay import PACK as NEURAL,FIXED as VECTOR,NEW as ORIGIN,digest as verify_model
from notes.p101.fit import context
from notes.p101.vector import embedding,shift
from solutions.v51 import rope,rope_cos_sin
from tools.sens import wikitext_segments

DEST = Path("corrected")
COUNT = 6


def build():
    code = allocator()
    assert hashlib.sha256(code).hexdigest()==CODE and code==(SRC/"compress.py").read_bytes()
    return (code.replace(b"class KVCompressor(Predictive):",b"class Readout(Predictive):")
            +b"\n"+Path("notes/p101/vector.py").read_bytes()+Path("notes/p101/extend.py.in").read_bytes())


def stage():
    digest()
    verify_model()
    code = build()
    coarse = (NEURAL/"compress.py").read_bytes()
    assert hashlib.sha256(coarse).hexdigest()==ORIGIN
    assert code==coarse.replace(b"326 - 171000/n",b"593 - 171000/n").replace(b"header[0]*486",b"header[0]*727")
    compile(code,"compress.py","exec")
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    shutil.copyfile(NEURAL/"assets.pt",DEST/"assets.pt")
    return files(DEST,hashlib.sha256(code).hexdigest(),VECTOR)


@torch.no_grad()
def main():
    tick = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    complete(SRC.parents[1]/"out")
    files(SRC,CODE,FIXED)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    model.requires_grad_(False)
    versions = [p._version for p in model.parameters()]
    orig,cold = get_codecs(SRC,model,tok)
    hashes = stage()
    fixed = torch.load(NEURAL/"assets.pt",map_location="cuda",weights_only=True)
    params = [t.float() for t in fixed[0]["additive"]]
    del fixed
    enc,dec = get_codecs(DEST,model,tok)
    data = ordinal.records(tok,COUNT,1031)+facts.examples(tok,COUNT,1032)
    assert len({tuple(d[1]) for d in data})==len(data)
    cases = [("shape",wikitext_segments(tok,7,n)[-1],None) for n in (4096,16384)]
    records,report = [],{}
    for kind,seq,tags in cases+data:
        n = len(seq)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        kv,queries,info = context(model,seq)
        obj,cost = transmit(enc.compress(kv,queries,info))
        got = dec.decompress(obj)
        torch.cuda.synchronize()
        elapsed = time.monotonic()-start
        peak = torch.cuda.max_memory_allocated()/2**30
        records.append(dict(n=n,wire=cost,ratio=n*147456/cost,elapsed=elapsed,peak=peak))
        prior = cold.decompress(obj)
        ref = shift(prior,embedding(cold,obj),params,cold.blocks,rope_cos_sin(n,128,"cuda"),rope)
        assert len(got)==36 and all(torch.equal(a,b) and a.isfinite().all() and a.shape==(1,8,n,128)
                                     for p,q in zip(got,ref) for a,b in zip(p,q))
        del ref
        if tags is None:
            print(records[-1],flush=True)
            del kv,queries,obj,got,prior
            continue
        src = facts if kind=="facts" else prompts
        req = src.request(tok,tags)
        teacher = score(model,kv,req)
        ok = (teacher.argmax(-1)==req[-1]).view(src.Q,src.T)
        row = report.setdefault(kind,dict(full=0))
        row["full"] += int(ok.all(1).sum())
        old,wire = transmit(orig.compress(kv,queries,info))
        def equal(a,b):
            if torch.is_tensor(a):
                return torch.equal(a,b)
            if isinstance(a,dict):
                return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
            if isinstance(a,(tuple,list)):
                return len(a)==len(b) and all(equal(c,d) for c,d in zip(a,b))
            return a==b
        assert equal(old,obj) and wire==cost
        for name,cache in (("new",got),("base",prior)):
            lp = score(model,cache,req)
            hits = (lp.argmax(-1)==req[-1]).view_as(ok) & ok
            m = row.setdefault(name,dict(kl=0.,spans=0,tokens=0,wire=0))
            m["kl"] += float((teacher.exp()*(teacher-lp)).sum(-1).mean())/COUNT
            m["spans"] += int(hits.all(1).sum())
            m["tokens"] += int(hits.sum())
            m["wire"] += cost
            m["ratio"] = N*147456*COUNT/m["wire"]
        print(kind,row["new"]["spans"],row["base"]["spans"],flush=True)
        del cache,old,kv,queries,got,obj,prior
        harness.check_hooks(model)
    assert versions==[p._version for p in model.parameters()]
    def diff(key):
        return sum(v["new"][key]-v["base"][key] for v in report.values())
    peak = max(v["peak"] for v in records)
    worst = max(v["elapsed"] for v in records)
    passed = (diff("kl")<0 and diff("spans")>0 and all(r["new"]["ratio"]>200 for r in report.values())
              and peak<=29 and worst<60 and report["facts"]["new"]["spans"]>=report["facts"]["base"]["spans"])
    result = dict(hashes=hashes,records=records,report=report,passed=passed,
                  corpus=hashlib.sha256(str(data).encode()).hexdigest(),peak=peak,worst=worst,
                  seconds=time.monotonic()-tick,gpu=torch.cuda.get_device_name())
    (OUT/"fit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("pass",passed,flush=True)


if __name__=="__main__":
    main()

