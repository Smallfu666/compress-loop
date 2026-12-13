"""Counterfactual diagnosis only. No deployable decisions, archives, or parameters saved."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import OUT,N,score,harness
from notes.p55.train import get_codecs,roundtrip
from notes.p60.basis import ASSET,control
from notes.p61.fit import SRC,CODE
from notes.p61 import prompts
from notes.p61.clean import clean_data
from notes.p75 import facts

COUNT = 8
LIMITS = (8192,768)


def probe(model,raw,actual,req):
    with torch.no_grad():
        teacher = score(model,raw,req)
    for pair in actual:
        for kv in pair:
            kv.requires_grad_(True)
    lp = score(model,actual,req)
    kl = (teacher.exp()*(teacher-lp)).sum(-1).mean()
    assert kl.isfinite()
    kl.backward()
    sensitivity = []
    error = []
    with torch.no_grad():
        for layer,(ref,approx) in enumerate(zip(raw,actual)):
            for x,y in zip(ref,approx):
                diff = y[0,:,1:].float()-x[0,:,1:].float()
                grad = y.grad[0,:,1:].float()
                sensitivity.append((diff*grad).sum(-1))
                err = diff.square().mean(-1)
                error.append(err/err.mean(1,keepdim=True).clamp_min(1e-9))
                y.grad = None
                y.requires_grad_(False)
    return teacher,lp.detach(),torch.stack(sensitivity),torch.stack(error)


@torch.no_grad()
def intervene(model,raw,actual,weights,req,teacher,baseline,report,width):
    gold = teacher.argmax(-1)
    valid = (gold==req[-1]).view(-1,width)
    report["full"] = report.get("full",0)+int(valid.all(-1).sum())
    def measure(arm,lp):
        kl = (teacher.exp()*(teacher-lp)).sum(-1).mean()
        assert kl.isfinite()
        ok = (gold==lp.argmax(-1)).view(-1,width) & valid
        m = report.setdefault(arm,dict(kl=0.,spans=0,tokens=0))
        m["kl"] += float(kl)/COUNT
        m["spans"] += int(ok.all(-1).sum())
        m["tokens"] += int(ok.sum())
    measure("coded",baseline)
    for variant,importance in weights.items():
        assert importance.shape==(72,8,N-1) and torch.isfinite(importance).all()
        idx = importance.flatten().topk(importance.numel()//min(LIMITS)).indices
        for divisor in LIMITS:
            n = importance.numel()//divisor
            mask = torch.zeros(importance.numel(),device="cuda",dtype=torch.bool)
            mask[idx[:n]] = True
            mask = mask.view(36,2,8,N-1,1)
            assert int(mask.sum())==n
            patch = []
            for l,(ref,approx) in enumerate(zip(raw,actual)):
                block = []
                for j,(x,y) in enumerate(zip(ref,approx)):
                    v = torch.where(mask[l,j][None],x[:,:,1:],y[:,:,1:])
                    block.append(torch.cat((y[:,:,:1],v),2))
                patch.append(tuple(block))
            measure(variant+str(divisor),score(model,patch,req))
            del patch


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    assert (SRC/"compress.py").read_bytes()==control(352)
    for name,digest in (("compress.py",CODE),("assets.pt",ASSET)):
        assert hashlib.sha256((SRC/name).read_bytes()).hexdigest()==digest
    model,tok = prompts.load()
    pair = get_codecs(SRC,model,tok)
    data = clean_data(tok,1650,COUNT,761)+facts.examples(tok,COUNT,762)
    assert len({tuple(x[1]) for x in data})==3*COUNT
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    torch.manual_seed(763)
    versions = [w._version for w in model.parameters()]
    report = {}
    worst = 0.
    for i,(kind,seq,tags) in enumerate(data):
        start_item = time.monotonic()
        source = facts if kind=="facts" else prompts
        req = source.request(tok,tags)
        with torch.no_grad():
            raw = prefill(model,seq)
            actual,wire = roundtrip(pair,raw,seq)
        teacher,base,impact,error = probe(model,raw,actual,req)
        row = report.setdefault(kind,dict(wire=0))
        row["wire"] += wire
        weights = dict(random=torch.rand_like(error),error=error,gradient=impact)
        intervene(model,raw,actual,weights,req,teacher,base,row,source.T)
        del raw,actual,teacher,base,impact,error,weights
        worst = max(worst,time.monotonic()-start_item)
        print(i,kind,row["coded"]["spans"],row["gradient768"]["spans"],flush=True)
    for r in report.values():
        r["base_ratio"] = 147456*N*COUNT/r["wire"]
    for arm in ("coded","gradient8192","gradient768","random8192","random768","error8192","error768"):
        print(arm,[r[arm] for r in report.values()],flush=True)
    def total(name,key):
        return sum(r[name][key] for r in report.values())
    advance = [k for k in ("gradient8192","gradient768")
               if total(k,"kl")<=total("coded","kl")*2/3 and total(k,"spans")>=total("coded","spans")+2]
    harness.check_hooks(model)
    assert [w._version for w in model.parameters()]==versions and all(w.grad is None for w in model.parameters())
    meta = dict(corpus=corpus,report=report,advance=advance,gpu=torch.cuda.get_device_name(),
                seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()/2**30,worst=worst)
    (OUT/"probe.json").write_text(json.dumps(meta,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
