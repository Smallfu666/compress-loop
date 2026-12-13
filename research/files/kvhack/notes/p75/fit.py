"""Distill a full-stack, per-position routing network on synthetic questions, recall and ordinary text."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import OUT,N,score,harness
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p60.basis import SRC,CODE,ASSET,control
from notes.p61 import prompts
from notes.p61.clean import clean_data
from notes.p72 import ordinal
from notes.p75 import facts
from notes.p75.network import inputs,route,adjust

DEST = Path("corrected")


def build():
    code = control(593)
    blob = Path("notes/p75/network.py").read_bytes()
    assert hashlib.sha256(code).hexdigest()==CODE and blob.startswith(b"import torch\n")
    return (code.replace(b"class KVCompressor(Residual):",b"class Frozen(Residual):")+
            blob[len(b"import torch\n"):]+Path("notes/p75/extend.py.in").read_bytes())


def save(params):
    blob = build()
    raw = torch.load(SRC/"assets.pt",map_location="cpu",weights_only=True)
    raw[0]["router"] = tuple(v.detach().cpu() for v in params)
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(blob)
    torch.save(raw,DEST/"assets.pt")
    b = (DEST/"assets.pt").read_bytes()
    assert len(blob)<1<<20 and len(b)<100<<20
    return dict(code=hashlib.sha256(blob).hexdigest(),assets=hashlib.sha256(b).hexdigest(),
                code_bytes=len(blob),asset_bytes=len(b))


def corpus(tok):
    docs = clean_data(tok,1590,15,751)
    def mix(data,m,count,seed):
        out = [(kind,seq,tags,prompts) for kind,seq,tags in data]
        out.extend((kind,seq,tags,facts) for kind,seq,tags in facts.examples(tok,m,seed))
        out.extend(("order-"+kind,seq,tags,ordinal) for kind,seq,tags in ordinal.records(tok,count,seed+2))
        return out
    fit = mix(docs[:20],16,6,752)
    test = mix(docs[20:],8,4,756)
    assert len({tuple(x[1]) for x in fit+test})==len(fit)+len(test)
    sha = hashlib.sha256(str([d[:3] for d in fit+test]).encode()).hexdigest()
    return fit,test,sha


def train(model,tok,control_pair,data):
    torch.manual_seed(751)
    a = torch.randn(3456,96,device="cuda")/(3456**.5)
    params = [a,torch.zeros(96,device="cuda"),torch.zeros(96,576,device="cuda"),torch.zeros(576,device="cuda")]
    for t in params:
        t.requires_grad_(True)
    optimizer = torch.optim.AdamW(params,lr=.003,weight_decay=.01)
    for epoch in range(2):
        for step,i in enumerate(torch.randperm(len(data)).tolist()):
            kind,seq,tags,source = data[i]
            req = source.request(tok,tags)
            with torch.no_grad():
                raw = prefill(model,seq)
                teacher = score(model,raw,req)
                valid = teacher.argmax(-1)==req[-1]
                obj,_ = transmit(control_pair[0].compress(raw,[],{}))
                dec = control_pair[1].decompress(obj)
                x = inputs(control_pair[1],obj)
                del raw
            optimizer.zero_grad(set_to_none=True)
            g = route(x,params)
            mapped = adjust(dec,g)
            if epoch==0 and step==0:
                assert all(torch.equal(x,y) for pair,orig in zip(mapped,dec) for x,y in zip(pair,orig))
            lp = score(model,mapped,req)
            kl = (teacher.exp()*(teacher-lp)).sum(-1)
            echo = -lp[torch.arange(len(lp),device="cuda"),req[-1]]
            nll = (valid*echo).sum()/valid.sum().clamp_min(1)
            early = kl.view(source.Q,source.T)[:,:4].mean()
            loss = .8*kl.mean()+.2*early+.3*nll+.8*g.square().mean()
            assert loss.isfinite()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params,.2,error_if_nonfinite=True)
            optimizer.step()
            if step%6==0:
                print("train",epoch,step,kind,float(loss.detach()),float(norm),float(g.detach().std()),flush=True)
            del mapped,dec,teacher,lp,loss,echo,nll,kl,early,g,x
    assert all(torch.isfinite(v).all() for v in params)
    return [p.detach() for p in params]


@torch.no_grad()
def evaluate(model,tok,original,variant,params,data):
    report = {}
    for i,(kind,seq,tags,source) in enumerate(data):
        req = source.request(tok,tags)
        raw = prefill(model,seq)
        teacher = score(model,raw,req)
        valid = (teacher.argmax(-1)==req[-1]).view(source.Q,source.T)
        rec = report.setdefault(kind,dict(full=0,count=0))
        rec["full"] += int(valid.all(1).sum())
        rec["count"] += 1
        obj,wire = transmit(original[0].compress(raw,[],{}))
        new,cost = transmit(variant[0].compress(raw,[],{}))
        assert cost==wire and new[0][1]==obj[0][1]
        assert torch.equal(variant[1].symbols(new[0]),original[1].symbols(obj[0]))
        assert all(torch.equal(x,y) for x,y in zip(new[1],obj[1]))
        prior = original[1].decompress(obj)
        fixed = variant[1].decompress(new)
        reference = adjust(prior,route(inputs(original[1],obj),params))
        assert all(torch.equal(x,y) for a,b in zip(reference,fixed) for x,y in zip(a,b))
        del reference
        for name,kv in (("control",prior),("dual",fixed)):
            m = rec.setdefault(name,dict(kl=0.,tokens=0,spans=0,wire=0))
            lp = score(model,kv,req)
            kl = (teacher.exp()*(teacher-lp)).sum(-1)
            assert torch.isfinite(kl).all()
            same = (lp.argmax(-1)==req[-1]).view(source.Q,source.T) & valid
            m["kl"] += float(kl.mean())
            m["tokens"] += int(same.sum())
            m["spans"] += int(same.all(1).sum())
            m["wire"] += wire
        del raw,teacher,prior,fixed,lp,kv
        if i%6==0:
            print("held",i,kind,flush=True)
    for rec in report.values():
        for name in ("control","dual"):
            m = rec[name]
            m["ratio"] = rec["count"]*N*147456/m["wire"]
            m["kl"] /= rec["count"]
    return report


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    assert hashlib.sha256((SRC/"assets.pt").read_bytes()).hexdigest()==ASSET
    compile(build(),"compress.py","exec")
    model,tok = prompts.load()
    fit,test,sha = corpus(tok)
    versions = [p._version for p in model.parameters()]
    original = get_codecs(SRC,model,tok)
    params = train(model,tok,original,fit)
    hashes = save(params)
    print("packed",hashes,sha,flush=True)
    pair = get_codecs(DEST,model,tok)
    report = evaluate(model,tok,original,pair,params,test)
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions and all(p.grad is None for p in model.parameters())
    def delta(k):
        return sum(r["dual"][k]-r["control"][k] for r in report.values())
    passed = (delta("kl")<0 and delta("spans")>=0 and all(r["dual"]["ratio"]>200 for r in report.values()))
    meta = dict(corpus=sha,hashes=hashes,report=report,passed=passed,gpu=torch.cuda.get_device_name(),
                seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()/2**30)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(report,passed,flush=True)


if __name__=="__main__":
    main()
