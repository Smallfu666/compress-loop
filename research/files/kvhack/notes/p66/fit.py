"""Fit group-specific rate-distortion curves for the scalar quantizer on actual primary codes."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import N, OUT, harness, score
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p60.basis import control,ASSET
from notes.p61.fit import SRC,CODE
from notes.p61.clean import clean_data
from notes.p61.prompts import T,Q,load,request
from solutions import v51

CAL,HOLD = 14,8
DEST = Path("corrected")
GRID = (.60,.71,.84,.92,1.,1.09,1.19,1.41,1.68)
G = 384


def build():
    blob = control(352)
    assert (SRC/"compress.py").read_bytes()==blob and hashlib.sha256(blob).hexdigest()==CODE
    a = blob.index(b"    def quantized(")
    b = blob.index(b"    @torch.no_grad()",a)
    blob = blob[:a]+Path("notes/p66/rate.py.in").read_bytes()+blob[b:]
    patches = [(b"        self.blocks = []",b'        self.blocks = []\n        self.factor = raw[0]["factor"].float().repeat_interleave(GROUP)'),
               (b"coeff = self.symbols(archive).T.float() * step",b"coeff = self.symbols(archive).T.float() * (self.factor*step)")]
    for old,new in patches:
        assert blob.count(old)==1
        blob = blob.replace(old,new)
    return blob


@torch.no_grad()
def project(encoder,decoded):
    rot = v51.rope_cos_sin(N,128,"cuda")
    side = {h:(a,s) for h,_,a,s in encoder.side}
    grads = []
    for b,(_,sk,uk,_,sv,uv,pred) in enumerate(encoder.blocks):
        out = []
        for j,scale in enumerate((sk,sv)):
            parts = []
            for l in range(18*b,18*b+18):
                g = decoded[l][j].grad[0,:,1:].transpose(0,1).float()
                if j==0:
                    g = v51.rope(g,rot[0][1:],rot[1][1:],inverse=True)
                for h in range(8):
                    idx = 16*l+8*j+h
                    if idx in side:
                        a,s = side[idx]
                        # Oblique projection: row-gradient times transpose of analysis @ synthesis.
                        g[:,h] -= .85*((g[:,h] @ s.T) @ a.T)
                parts.append(g.flatten(1))
            out.append(torch.cat(parts,1)*scale)
            del parts
        gk,gv = out
        v = gv @ uv.T
        # Conditional V quantization tracks the part of the K prediction inside the V subspace.
        k = gk @ uk.T + gv @ pred.T - v @ (pred @ uv.T).T
        grads.extend((k,v))
        del gk,gv,out
    return torch.cat(grads,1)


def entropy(x):
    q = x.T.contiguous().reshape(G,-1).clamp(-63,63).long()
    offsets = torch.arange(G,device=x.device)[:,None]*128
    counts = torch.bincount((q+63+offsets).flatten(),minlength=G*128).view(G,128).float()
    p = counts/q.size(1)
    return -(p*p.clamp_min(1e-12).log2()).sum(1)


@torch.no_grad()
def curves(encoder,raw,decoded,step):
    gradients = project(encoder,decoded)
    weights = gradients.square()
    weights /= weights.sum().clamp_min(1e-30)
    del gradients
    codes = encoder.analyze(raw)
    rough = torch.cat([a for k,v,c in codes for a in (k,v-k@c)],1)
    del codes
    dr = []
    for mult in GRID:
        d = step*mult
        q = (rough/d).round()
        loss = ((rough-q*d).square()*weights).sum(0).view(G,8).sum(1)
        rate = entropy(q[::5])
        dr.append(torch.stack((loss,rate)))
    table = torch.stack(dr)
    assert torch.isfinite(table).all()
    return table


def fit(model,tok,pair,records):
    meters = torch.zeros(len(GRID),2,G,device="cuda")
    for i,(kind,seq,tags) in enumerate(records):
        req = request(tok,tags)
        with torch.no_grad():
            raw = prefill(model,seq)
            teacher = score(model,raw,req)
            obj,_ = transmit(pair[0].compress(raw,[],{}))
            decoded = pair[1].decompress(obj)
        for entry in decoded:
            for t in entry:
                t.requires_grad_(True)
        lp = score(model,decoded,req)
        kl = (teacher.exp()*(teacher-lp)).sum(-1).view(Q,T)
        loss = .3*kl[:,:8].mean()+.7*kl[:,8:].mean()
        assert torch.isfinite(loss)
        loss.backward()
        meters += curves(pair[0],raw,decoded,obj[0][1])
        if i%4==0:
            print("calibration",i,kind,float(loss.detach()),flush=True)
        del raw,decoded,teacher,lp,obj,loss,kl
    return choose(meters/len(records))


def choose(table):
    j = GRID.index(1.)
    d,r = table.unbind(1)
    # Shrink group-specific predictions toward the uniform prior for small calibration sets.
    d = d/d[j].mean().clamp_min(1e-16)
    d = .80*d+.20*d.mean(1,keepdim=True)
    limit = r[j].sum()
    lo,hi = 0.,1000.
    cols = torch.arange(G,device="cuda")
    best = torch.full_like(cols,j)
    for _ in range(32):
        mid = (lo+hi)/2
        choices = (d+mid*r).argmin(0)
        if r[choices,cols].sum()>limit:
            lo = mid
        else:
            best = choices
            hi = mid
    factor = torch.tensor(GRID,device="cuda")[best]
    stats = dict(groups=torch.bincount(best,minlength=len(GRID)).tolist(),bits=float(r[best,cols].sum()*8),
                 base=float(limit*8),distortion=float(d[best,cols].sum()/d[j].sum()))
    print("allocation",stats,flush=True)
    return factor.cpu(),stats


def stage(factor):
    code = build()
    raw = torch.load(SRC/"assets.pt",map_location="cpu",weights_only=True)
    raw[0]["factor"] = factor
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    torch.save(raw,DEST/"assets.pt")
    fixed = (DEST/"assets.pt").read_bytes()
    assert len(fixed)<=100<<20 and len(code)<=1<<20
    return dict(code=hashlib.sha256(code).hexdigest(),assets=hashlib.sha256(fixed).hexdigest(),
                code_bytes=len(code),asset_bytes=len(fixed))


@torch.no_grad()
def evaluate(model,tok,pairs,samples):
    out = {}
    for kind in ("text","symbols"):
        report = {k:dict(kl=0.,wire=0,tokens=0,spans=0,step=0.) for k in pairs}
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
            for k,(enc,dec) in pairs.items():
                ids = torch.tensor([seq],device="cuda")
                obj,wire = transmit(enc.compress(raw,[],dict(input_ids=ids)))
                decoded = dec.decompress(obj)
                lp = score(model,decoded,req)
                kl = (prior.exp()*(prior-lp)).sum(-1)
                assert torch.isfinite(kl).all()
                m = report[k]
                m["step"] += float(obj[0][1])/HOLD
                m["wire"] += wire
                m["kl"] += float(kl.mean())/HOLD
                tally(m,valid & (gold==lp.argmax(-1)).view(Q,T))
                del decoded,lp,obj
            del raw
        for m in report.values():
            m["ratio"] = N*147456*HOLD/m["wire"]
        out[kind] = dict(full=full,**report)
        print(kind,out[kind],flush=True)
    return out


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    assert hashlib.sha256((SRC/"assets.pt").read_bytes()).hexdigest()==ASSET
    compile(build(),"compress.py","exec")
    model,tok = load()
    versions = [p._version for p in model.parameters()]
    data = clean_data(tok,1110,CAL+HOLD,661)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    base = get_codecs(SRC,model,tok)
    factor,stats = fit(model,tok,base,data[:2*CAL])
    hashes = stage(factor)
    print("packed",hashes,corpus,flush=True)
    pairs = dict(control=base,dual=get_codecs(DEST,model,tok))
    report = evaluate(model,tok,pairs,data[2*CAL:])
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions and all(p.grad is None for p in model.parameters())
    def delta(k):
        return sum(v["dual"][k]-v["control"][k] for v in report.values())
    passed = (delta("kl")<0 and delta("spans")>=0
              and all(v["dual"]["ratio"]>300 for v in report.values()))
    meta = dict(allocation=stats,hashes=hashes,corpus=corpus,report=report,passed=passed,gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
