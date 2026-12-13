"""End-to-end additive healing of the exact high-compression packet."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import OUT,N,REV,harness,score
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p61 import prompts
from notes.p61.clean import clean_data
from notes.p72 import ordinal
from notes.p75 import facts
from notes.p82.fit import build as allocator
from notes.p97.fit import SRC,CODE,FIXED,complete,files
from notes.p101.vector import embedding,shift
from solutions.v51 import rope,rope_cos_sin
from tools.sens import wikitext_segments

DEST = Path("corrected")
COUNT = 6


def build():
    code = allocator().replace(b"593 - 171000/n",b"326 - 171000/n").replace(b"header[0]*727",b"header[0]*486")
    assert hashlib.sha256(code).hexdigest()==CODE and code==(SRC/"compress.py").read_bytes()
    return (code.replace(b"class KVCompressor(Predictive):",b"class Readout(Predictive):")
            +b"\n"+Path("notes/p101/vector.py").read_bytes()+Path("notes/p101/extend.py.in").read_bytes())


def stage(params):
    code = build()
    compile(code,"compress.py","exec")
    raw = torch.load(SRC/"assets.pt",map_location="cpu",weights_only=True)
    raw[0]["additive"] = tuple(x.detach().half().cpu() for x in params)
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    torch.save(raw,DEST/"assets.pt")
    return files(DEST,hashlib.sha256(code).hexdigest(),hashlib.sha256((DEST/"assets.pt").read_bytes()).hexdigest())


def context(model,seq):
    harness.ST.update(mode="prefill",W=128,queries={},masks={})
    raw = prefill(model,seq)
    q = [harness.ST["queries"][i] for i in range(36)]
    return raw,q,dict(input_ids=torch.tensor([seq],device="cuda"),context_length=len(seq),query_window=128)


@torch.no_grad()
def examples(model,tok,orig,cold,data):
    rows = []
    for kind,seq,tags in data:
        req = (facts if kind=="facts" else ordinal).request(tok,tags)
        raw,q,info = context(model,seq)
        obj,_ = transmit(orig.compress(raw,q,info))
        teacher = score(model,raw,req)
        rows.append((obj,req,teacher))
        del raw,q
        if len(rows)%6==0:
            print("cached",len(rows),flush=True)
    return rows


@torch.enable_grad()
def train(model,cold,rows):
    torch.manual_seed(1010)
    params = [torch.randn(3456,64,device="cuda")/3456**.5,torch.zeros(64,device="cuda"),
              torch.zeros(64,2*36*1024,device="cuda")]
    for t in params:
        t.requires_grad_()
    optimizer = torch.optim.AdamW(params,lr=.002,weight_decay=.015)
    rot = rope_cos_sin(N,128,"cuda")
    for epoch in range(2):
        for step,i in enumerate(torch.randperm(len(rows)).tolist()):
            obj,req,teacher = rows[i]
            with torch.no_grad():
                prior = cold.decompress(obj)
                x = embedding(cold,obj)
            optimizer.zero_grad(set_to_none=True)
            new = shift(prior,x,params,cold.blocks,rot,rope)
            if epoch==step==0:
                assert all(torch.equal(a,b) for p,q in zip(new,prior) for a,b in zip(p,q))
            lp = score(model,new,req)
            kl = (teacher.exp()*(teacher-lp)).sum(-1)
            valid = teacher.argmax(-1)==req[-1]
            nll = -lp[torch.arange(len(lp),device="cuda"),req[-1]]
            loss = kl.mean()+.25*(nll*valid).sum()/valid.sum().clamp_min(1)
            assert loss.isfinite()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,.2,error_if_nonfinite=True)
            optimizer.step()
            if step%6==0:
                print("train",epoch,step,float(loss.detach()),flush=True)
            del lp,new,prior,x,kl,nll,loss
    return [w.detach().half().float() for w in params]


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
    training = ordinal.records(tok,10,1011)+facts.examples(tok,10,1012)
    params = train(model,cold,examples(model,tok,orig,cold,training))
    assert all(p.grad is None for p in model.parameters())
    hashes = stage(params)
    enc,dec = get_codecs(DEST,model,tok)
    data = clean_data(tok,3200,COUNT,1013)+facts.examples(tok,COUNT,1014)
    assert len({tuple(d[1]) for d in data+training})==len(data)+len(training)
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
    passed = (diff("kl")<0 and diff("spans")>=0 and all(r["new"]["ratio"]>300 for r in report.values())
              and peak<=29 and worst<60 and report["facts"]["new"]["spans"]>=report["facts"]["base"]["spans"])
    result = dict(hashes=hashes,records=records,report=report,passed=passed,
                  corpus=hashlib.sha256(str(training+data).encode()).hexdigest(),peak=peak,worst=worst,
                  seconds=time.monotonic()-tick,gpu=torch.cuda.get_device_name())
    (OUT/"fit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("pass",passed,flush=True)


if __name__=="__main__":
    main()
