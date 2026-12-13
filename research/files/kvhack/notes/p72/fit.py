"""Learn the transmitted directions through hard four-level quantization, offline only."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import OUT, N, score, harness
from notes.p55.train import get_codecs, roundtrip
from notes.p56.audit import PACK, digest
from notes.p56.fit import transmit
from notes.p58.fit import stage, DEST
from notes.p60.basis import SRC, CODE, ASSET, control
from notes.p72.ordinal import load, records, request, T, Q
from solutions.v51 import rope, rope_cos_sin

CAL, HOLD = 16, 8


def build():
    return control(593)


def reparam(initial,changes):
    def modify(x,d):
        return x + x.square().mean().sqrt().clamp_min(1e-8)*d
    return [(idx,mu,modify(a,changes[2*i]),modify(b,changes[2*i+1]))
            for i,(idx,mu,a,b) in enumerate(initial)]


def simulate(raw,coarse,side,codec):
    c,s = (t[1:] for t in rope_cos_sin(N,128,"cuda"))
    latent = []
    for idx,mu,a,_ in side:
        l,j,h = idx//16, (idx//8)%2, idx%8
        x = raw[l][j][0,h,1:].float()-coarse[l][j][0,h,1:].float()
        if j==0:
            x = rope(x[:,None],c,s,inverse=True)[:,0]
        latent.append((x-mu) @ a)
    z = torch.cat(latent,1)
    hard = codec.unpack(codec.pack(z.detach()))
    # Subtract before the addition so the forward pass is bit-exact.
    z = hard + (z-z.detach())
    recon = {}
    for (idx,mu,_,b),part in zip(side,z.split([v[3].size(0) for v in side],1)):
        l,j,h = idx//16, (idx//8)%2, idx%8
        x = part @ b + mu
        if j==0:
            x = rope(x[:,None],c,s)[:,0]
        y = coarse[l][j][0,h]
        recon[idx] = torch.cat((y[:1],(y[1:].float()+x).bfloat16()),0)
    def replace(t,base):
        heads = [recon.get(base+h,t[0,h]) for h in range(8)]
        return torch.stack(heads)[None]
    return [tuple(replace(x,16*l+8*j) for j,x in enumerate(pair)) for l,pair in enumerate(coarse)]


def train(model,tok,base,original,docs):
    initial = original[0].side
    delta = [torch.zeros_like(x,requires_grad=True) for _,_,a,b in initial for x in (a,b)]
    opt = torch.optim.AdamW(delta,lr=.012,weight_decay=.02,eps=1e-9)
    torch.manual_seed(721)
    for epoch in range(2):
        for step,i in enumerate(torch.randperm(len(docs)).tolist()):
            kind,seq,tags = docs[i]
            req = request(tok,tags)
            with torch.no_grad():
                raw = prefill(model,seq)
                teacher = score(model,raw,req)
                valid = teacher.argmax(-1)==req[-1]
                coarse,_ = roundtrip(base,raw,seq)
            opt.zero_grad(set_to_none=True)
            dec = simulate(raw,coarse,reparam(initial,delta),original[1])
            if not epoch and not step:
                check,_ = roundtrip(original,raw,seq)
                assert all(torch.equal(x,y) for a,b in zip(check,dec) for x,y in zip(a,b))
                del check
            lp = score(model,dec,req)
            kl = (teacher.exp()*(teacher-lp)).sum(-1).view(Q,T)
            nll = -lp[torch.arange(len(lp),device="cuda"),req[-1]]
            echo = (valid*nll).sum()/valid.sum().clamp_min(1)
            drift = torch.cat([x.flatten() for x in delta]).square().mean()
            loss = .75*kl.mean()+.25*kl[:,:8].mean()+.35*echo+.18*drift
            assert loss.isfinite()
            loss.backward()
            assert all(d.grad is not None for d in delta)
            norm = torch.nn.utils.clip_grad_norm_(delta,.5,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for d in delta:
                    d.clamp_(-.25,.25)
            if step%4==0:
                print(epoch,step,kind,float(loss.detach()),float(norm),float(drift.detach()),flush=True)
            del raw,coarse,dec,lp,teacher,kl,nll,loss,echo,drift
    with torch.no_grad():
        return [(i,m.cpu(),a.cpu(),b.cpu()) for i,m,a,b in reparam(initial,delta)]


@torch.no_grad()
def evaluate(model,tok,base,original,variant,held):
    results = {}
    for kind in ("text","symbols"):
        totals = {a:dict(spans=0,tokens=0,opening=0,late=0,kl=0.,wire=0) for a in ("control","dual")}
        full = dict(spans=0,tokens=0,opening=0,late=0)
        def tally(row,x):
            row["tokens"] += int(x.sum())
            row["spans"] += int(x.all(1).sum())
            row["opening"] += int(x[:,:8].all(1).sum())
            row["late"] += int(x[:,64:].all(1).sum())
        for shard,seq,tags in held:
            if kind!=shard:
                continue
            raw = prefill(model,seq)
            req = request(tok,tags)
            prior = score(model,raw,req)
            gold = prior.argmax(-1)
            valid = (gold==req[-1]).view(Q,T)
            tally(full,valid)
            obj,wire = transmit(original[0].compress(raw,[],{}))
            other,extra = transmit(variant[0].compress(raw,[],{}))
            assert wire==extra and obj[0][1]==other[0][1]
            assert torch.equal(original[1].symbols(obj[0]),variant[1].symbols(other[0]))
            decoded = original[1].decompress(obj)
            corrected = variant[1].decompress(other)
            check = simulate(raw,base[1].decompress(obj[0]),variant[0].side,variant[1])
            assert all(torch.equal(x,y) for ax,ay in zip(check,corrected) for x,y in zip(ax,ay))
            del check
            for name,kv in (("control",decoded),("dual",corrected)):
                lp = score(model,kv,req)
                m = totals[name]
                kl = (prior.exp()*(prior-lp)).sum(-1)
                assert torch.isfinite(kl).all()
                tally(m,valid & (lp.argmax(-1)==gold).view(Q,T))
                m["kl"] += float(kl.mean())/(len(held)//2)
                m["wire"] += wire
            del decoded,corrected,raw,kv,prior,lp
        for m in totals.values():
            m["ratio"] = N*147456*(len(held)//2)/m["wire"]
        results[kind] = dict(full=full,**totals)
        print(kind,results[kind],flush=True)
    return results


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    assert hashlib.sha256((SRC/"assets.pt").read_bytes()).hexdigest()==ASSET
    digest()
    compile(build(),"compress.py","exec")
    model,tok = load()
    fit,held = records(tok,CAL,721),records(tok,HOLD,722)
    assert len({tuple(d[1]) for d in fit+held})==2*(CAL+HOLD)
    corpus = hashlib.sha256(str(fit+held).encode()).hexdigest()
    versions = [p._version for p in model.parameters()]
    original = get_codecs(SRC,model,tok)
    base = get_codecs(PACK,model,tok)
    for codec in base:
        codec.enabled = False
    side = train(model,tok,base,original,fit)
    hashes = stage(side)
    assert hashes["code"]==CODE and hashes["assets"]!=ASSET
    print("packed",hashes,corpus,flush=True)
    variant = get_codecs(DEST,model,tok)
    report = evaluate(model,tok,base,original,variant,held)
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions and all(p.grad is None for p in model.parameters())
    def delta(k):
        return sum(v["dual"][k]-v["control"][k] for v in report.values())
    passed = (delta("kl")<0 and delta("spans")>=0 and all(v["dual"]["ratio"]>200 for v in report.values()))
    meta = dict(hashes=hashes,corpus=corpus,report=report,passed=passed,gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
