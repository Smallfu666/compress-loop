"""Allocate a single response-weighted cross-head space on top of a frozen primary stream."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import N, OUT, harness, score
from notes.p55.train import get_codecs,roundtrip
from notes.p56.audit import PACK, digest
from notes.p60.basis import control,SRC,ASSET
from notes.p61.clean import clean_data
from notes.p61.prompts import T,Q,load,request
from solutions import v51

D, R, FIT, HOLD = 40*128,384,16,7
DEST = Path("corrected")


def build():
    base,body = control(593).split(b"class KVCompressor(Residual):")
    assert b"self.side" in body
    return base+Path("notes/p63/global.py.in").read_bytes()


def stage(raw,side):
    raw[0]["side"] = side
    code = build()
    compile(code,"compress.py","exec")
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    torch.save(raw,DEST/"assets.pt")
    asset = (DEST/"assets.pt").read_bytes()
    assert len(asset)<=100<<20 and len(code)<=1<<20
    return dict(code=hashlib.sha256(code).hexdigest(),assets=hashlib.sha256(asset).hexdigest(),
                code_bytes=len(code),asset_bytes=len(asset))


@torch.no_grad()
def update(stats,idxs,raw,decoded):
    cos,sin = v51.rope_cos_sin(N,128,"cuda")
    parts,grads = [],[]
    for idx in idxs:
        l,j,h = idx//16,(idx//8)%2,idx%8
        x = raw[l][j][0,h,1:].float()-decoded[l][j][0,h,1:].float()
        g = decoded[l][j].grad[0,h,1:].float()
        if j==0:
            x = v51.rope(x[:,None],cos[1:],sin[1:],inverse=True)[:,0]
            g = v51.rope(g[:,None],cos[1:],sin[1:],inverse=True)[:,0]
        parts.append(x)
        grads.append(g)
    e,g = torch.cat(parts,1),torch.cat(grads,1)
    mu,ee,gg = stats
    mu.add_(e.mean(0))
    ee.addmm_(e.T,e,alpha=1/(N-1))
    norm = g.square().sum()
    assert torch.isfinite(norm) and norm>0
    g = g/norm.sqrt()
    gg.addmm_(g.T,g)


@torch.no_grad()
def solve(stats,idxs):
    mu,e,g = (a/(2*FIT) for a in stats)
    e = e-mu[:,None]*mu[None,:]
    scale = e.diagonal().clamp_min(1e-10).sqrt()
    # Unit marginal error variance makes ridge regularization comparable between K and V.
    e = e/scale[:,None]/scale[None,:]
    g = g*scale[:,None]*scale[None,:]
    d,u = torch.linalg.eigh((e+e.T)*.5)
    s = (d.clamp_min(0)+.03).sqrt()
    a = u*s[None,:]
    impact = a.T @ g @ a
    eig,v = torch.linalg.eigh((impact+impact.T)*.5)
    w = v[:,-R:].contiguous()
    analysis = ((u/s[None,:]) @ w)/scale[:,None]
    synthesis = ((a @ w)*scale[:,None]).T.contiguous()
    err = (synthesis @ analysis-torch.eye(R,device="cuda")).abs().max()
    assert torch.isfinite(eig).all() and float(err)<.002
    energy = float(eig[-R:].sum()/eig.clamp_min(0).sum())
    print("algebra",float(err),energy,flush=True)
    return (idxs,mu.cpu(),analysis.contiguous().cpu(),synthesis.cpu()),energy


def directions(model,tok,coarse,idxs,samples):
    stats = [torch.zeros(d,device="cuda") for d in ((D,),(D,D),(D,D))]
    for i,(kind,seq,tags) in enumerate(samples):
        req = request(tok,tags)
        with torch.no_grad():
            raw = prefill(model,seq)
            teacher = score(model,raw,req)
            decoded,_ = roundtrip(coarse,raw,seq)
        for pair in decoded:
            for t in pair:
                t.requires_grad_(True)
        lp = score(model,decoded,req)
        kl = (teacher.exp()*(teacher-lp)).sum(-1).view(Q,T)
        loss = .3*kl[:,:8].mean()+.7*kl[:,8:].mean()
        assert loss.isfinite()
        loss.backward()
        update(stats,idxs,raw,decoded)
        if i%4==0:
            print("fit",i,kind,float(loss.detach()),flush=True)
        del raw,decoded,teacher,lp,loss,kl
    return solve(stats,idxs)


@torch.no_grad()
def evaluate(model,tok,pairs,samples):
    out = {}
    for kind in ("text","symbols"):
        report = {k:dict(kl=0.,wire=0,tokens=0,spans=0) for k in pairs}
        full = dict(tokens=0,spans=0)
        for shard,seq,tags in samples:
            if shard!=kind:
                continue
            req = request(tok,tags)
            raw = prefill(model,seq)
            prior = score(model,raw,req)
            gold = prior.argmax(-1)
            valid = (gold==req[-1]).view(Q,T)
            def tally(m,correct):
                m["tokens"] += int(correct.sum())
                m["spans"] += int(correct.all(1).sum())
            tally(full,valid)
            sizes = []
            for k,runners in pairs.items():
                decoded,wire = roundtrip(runners,raw,seq)
                lp = score(model,decoded,req)
                kl = (prior.exp()*(prior-lp)).sum(-1)
                assert torch.isfinite(kl).all()
                m = report[k]
                m["wire"] += wire
                sizes.append(wire)
                m["kl"] += float(kl.mean())/HOLD
                tally(m,valid & (gold==lp.argmax(-1)).view(Q,T))
                del decoded,lp
            assert len(set(sizes))==1
            del raw
        for m in report.values():
            m["ratio"] = N*147456*HOLD/m["wire"]
        out[kind] = dict(full=full,**report)
        print(kind,out[kind],flush=True)
    return out


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    print(digest(),flush=True)
    assert hashlib.sha256((SRC/"assets.pt").read_bytes()).hexdigest()==ASSET
    fixed = torch.load(SRC/"assets.pt",weights_only=True,map_location="cpu")
    ranks = {h:a.size(1) for h,m,a,b in fixed[0]["side"]}
    idxs = sorted(ranks,key=lambda h:(-ranks[h],h))[:40]
    assert len(idxs)*128==D
    print("heads",idxs,flush=True)
    model,tok = load()
    data = clean_data(tok,820,FIT+HOLD,631)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    versions = [p._version for p in model.parameters()]
    coarse = get_codecs(PACK,model,tok)
    for c in coarse:
        c.enabled = False
    side,energy = directions(model,tok,coarse,idxs,data[:2*FIT])
    hashes = stage(fixed,side)
    print("packed",hashes,corpus,flush=True)
    pairs = dict(control=get_codecs(SRC,model,tok),dual=get_codecs(DEST,model,tok))
    report = evaluate(model,tok,pairs,data[2*FIT:])
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions and all(p.grad is None for p in model.parameters())
    def delta(k):
        return sum(v["dual"][k]-v["control"][k] for v in report.values())
    passed = delta("kl")<0 and delta("spans")>=0 and all(v["dual"]["ratio"]>200 for v in report.values())
    meta = dict(hashes=hashes,corpus=corpus,report=report,passed=passed,heads=idxs,energy=energy,
                gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
