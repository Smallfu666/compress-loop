"""Reduced-rank multivariate regression of missing K and V detail on received spatial context."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import OUT,N,harness,score
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p60.basis import SRC,CODE,ASSET,control
from notes.p61.prompts import load, request, T, Q
from notes.p61.clean import clean_data
from notes.p73.temporal import neighborhood,restore,rope,rope_cos_sin

DEST = Path("corrected")
CAL,HOLD,RANK = 20,8,128
DIM = 3*(3072+384)
WIDTH = 36*2*8*128


def build():
    code = control(593)
    assert hashlib.sha256(code).hexdigest()==CODE
    temporal = Path("notes/p73/temporal.py").read_bytes()
    header = b"import torch\nfrom solutions.v51 import rope, rope_cos_sin\n"
    assert temporal.startswith(header)
    return code.replace(b"class KVCompressor(Residual):",b"class Frozen(Residual):")+temporal[len(header):]+Path("notes/p73/extend.py.in").read_bytes()


def save(factors):
    code = build()
    raw = torch.load(SRC/"assets.pt",map_location="cpu",weights_only=True)
    raw[0]["temporal"] = tuple(x.cpu() for x in factors)
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    torch.save(raw,DEST/"assets.pt")
    b = (DEST/"assets.pt").read_bytes()
    assert len(code)<1<<20 and len(b)<100<<20
    return dict(code=hashlib.sha256(code).hexdigest(),code_bytes=len(code),
                assets=hashlib.sha256(b).hexdigest(),asset_bytes=len(b))


def errors(raw,decoded):
    y = torch.empty((N-1,36,2,8,128),device="cuda")
    c,s = rope_cos_sin(N,128,"cuda")
    for l,(a,b) in enumerate(zip(raw,decoded)):
        for j,(x,t) in enumerate(zip(a,b)):
            e = (x[0,:,1:].float()-t[0,:,1:].float()).transpose(0,1)
            if j==0:
                e = rope(e,c[1:],s[1:],inverse=True)
            y[:,l,j] = e
    return y.flatten(1)


def factors(model,original,train):
    gram = torch.zeros(DIM,DIM,device="cuda")
    cross = torch.zeros(DIM,WIDTH,device="cuda")
    total = torch.zeros(DIM,device="cuda")
    mass = torch.zeros(WIDTH,device="cuda")
    square = torch.zeros_like(mass)
    for i,(kind,seq,_) in enumerate(train):
        raw = prefill(model,seq)
        obj,_ = transmit(original[0].compress(raw,[],{}))
        decoded = original[1].decompress(obj)
        x = neighborhood(original[1],obj)
        y = errors(raw,decoded)
        total += x.sum(0)
        mass += y.sum(0)
        square += y.square().sum(0)
        gram.addmm_(x.T,x)
        cross.addmm_(x.T,y)
        if i%5==0:
            print("moments",i,kind,flush=True)
        del raw,decoded,obj,x,y
    n = len(train)*(N-1)
    xm,ym = total/n,mass/n
    gram.div_(n).addmm_(xm[:,None],xm[None],alpha=-1)
    cross.div_(n).addmm_(xm[:,None],ym[None],alpha=-1)
    scale = (square/n-ym.square()).view(576,128).mean(1).clamp_min(1e-10).sqrt().repeat_interleave(128)
    cross.div_(scale)
    gram.diagonal().add_(gram.diagonal().clamp_min(1e-4)*.08)
    lower = torch.linalg.cholesky(gram)
    whitened = torch.linalg.solve_triangular(lower,cross,upper=False)
    del gram,cross
    # Randomized subspace iteration in the smaller feature space.
    torch.manual_seed(731)
    q = torch.randn(DIM,RANK+48,device="cuda")
    cov = whitened @ whitened.T
    for _ in range(5):
        q = torch.linalg.qr(cov @ q,mode="reduced").Q
    energy,v = torch.linalg.eigh(q.T @ cov @ q)
    top = (q @ v[:,-RANK:]).contiguous()
    left = torch.linalg.solve_triangular(lower.T,top,upper=True)
    right = (top.T @ whitened)*scale
    # Equalize factor magnitudes before rounding the deployable matrices.
    gain = (right.abs().amax(1)/left.abs().amax(0).clamp_min(1e-9)).sqrt()
    left = (left*gain).half().contiguous()
    right = (right/gain[:,None]).view(RANK,36,2048).transpose(0,1).half().contiguous()
    assert all(torch.isfinite(x).all() for x in (xm,ym,left,right))
    print("captured",float(energy[-RANK:].sum()/WIDTH),flush=True)
    return (xm,ym.view(36,2048),left,right),scale


def identical(a,b):
    if type(a)!=type(b):
        return False
    if torch.is_tensor(a):
        return torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(identical(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(identical(x,y) for x,y in zip(a,b))
    return a==b


def compare(model,tok,original,test,weights,scale,held):
    results = {}
    for kind in ("text","symbols"):
        full = dict(spans=0,tokens=0)
        totals = {name:dict(kl=0.,mse=0.,wire=0,tokens=0,spans=0) for name in ("control","dual")}
        for shard,seq,tags in held:
            if kind!=shard:
                continue
            raw = prefill(model,seq)
            req = request(tok,tags)
            teacher = score(model,raw,req)
            valid = (teacher.argmax(-1)==req[-1]).view(Q,T)
            full["spans"] += int(valid.all(1).sum())
            full["tokens"] += int(valid.sum())
            baseline,wire = transmit(original[0].compress(raw,[],{}))
            result,actual = transmit(test[0].compress(raw,[],{}))
            assert actual==wire and identical(baseline,result)
            prior = original[1].decompress(baseline)
            fixed = test[1].decompress(result)
            check = restore(original[1],original[1].decompress(baseline),baseline,weights)
            assert identical(check,fixed)
            del check
            for name,kv in (("control",prior),("dual",fixed)):
                row = totals[name]
                e = errors(raw,kv)
                row["mse"] += float(e.div_(scale).square_().mean())/HOLD
                del e
                lp = score(model,kv,req)
                kl = (teacher.exp()*(teacher-lp)).sum(-1)
                assert torch.isfinite(kl).all()
                ok = valid & (lp.argmax(-1)==req[-1]).view(Q,T)
                row["spans"] += int(ok.all(1).sum())
                row["tokens"] += int(ok.sum())
                row["wire"] += actual
                row["kl"] += float(kl.mean())/HOLD
            del raw,prior,fixed,kv,teacher,lp
        for row in totals.values():
            row["ratio"] = 147456*N*HOLD/row["wire"]
        results[kind] = dict(full=full,**totals)
        print(kind,results[kind],flush=True)
    return results


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    assert hashlib.sha256((SRC/"assets.pt").read_bytes()).hexdigest()==ASSET
    compile(build(),"compress.py","exec")
    model,tok = load()
    data = clean_data(tok,1450,CAL+HOLD,731)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    versions = [p._version for p in model.parameters()]
    original = get_codecs(SRC,model,tok)
    weights,scale = factors(model,original,data[:2*CAL])
    hashes = save(weights)
    print("packed",corpus,hashes,flush=True)
    test = get_codecs(DEST,model,tok)
    report = compare(model,tok,original,test,weights,scale,data[2*CAL:])
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions
    def delta(k):
        return sum(v["dual"][k]-v["control"][k] for v in report.values())
    passed = (delta("mse")<0 and delta("kl")<0 and delta("spans")>=0
              and all(v["dual"]["ratio"]>200 for v in report.values()))
    result = dict(hashes=hashes,corpus=corpus,report=report,passed=passed,gpu=torch.cuda.get_device_name(),
                  seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()/2**30)
    (OUT/"fit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
