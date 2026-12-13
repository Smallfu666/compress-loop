"""Learn a per-head log-RMS correction for decoded keys and test it on serialized #178 archives."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import OUT, N, score, harness
from notes.p55.train import get_codecs, roundtrip
from notes.p60.basis import SRC, ASSET, CODE, control
from notes.p61.prompts import load, request, T, Q
from notes.p61.clean import clean_data

DEST = Path("corrected")
SURFACE = Path("notes/p64/surface.py.in")
FIT, HOLD = 24, 14
LAYERS, HEADS = 36, 8
KEEP = .02


def surface():
    # Training and evaluation run the exact source that is packed into compress.py.
    space = {"__name__":"p64_surface","torch":torch,"os":os,"Frozen":object}
    exec(compile(SURFACE.read_bytes(),str(SURFACE),"exec"),space)
    return space["p64_features"],space["p64_repair"],space["P64_FEATURES"]


def build():
    code = control(593)
    assert hashlib.sha256(code).hexdigest()==CODE and (SRC/"compress.py").read_bytes()==code
    old = b"class KVCompressor(Residual):"
    assert code.count(old)==1 and b"p64_" not in code and b"P64_" not in code
    return code.replace(old,b"class Frozen(Residual):")+b"\n\n"+SURFACE.read_bytes()


def save(weights):
    blob = build()
    raw = torch.load(SRC/"assets.pt",map_location="cpu",weights_only=True)
    assert isinstance(raw[0],dict) and "surface" not in raw[0]
    raw[0]["surface"] = weights.float().cpu().contiguous()
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(blob)
    torch.save(raw,DEST/"assets.pt")
    asset = (DEST/"assets.pt").read_bytes()
    assert len(asset)<=100<<20 and len(blob)<=1<<20
    return dict(code=hashlib.sha256(blob).hexdigest(),assets=hashlib.sha256(asset).hexdigest(),
                code_bytes=len(blob),asset_bytes=len(asset))


def log_rms(k):
    return .5*k.float().square().mean(-1).clamp_min(1e-12).log()


def solve(gram,cross):
    eye = torch.eye(gram.shape[-1],dtype=gram.dtype,device=gram.device)
    ridge = 1e-4*gram.diagonal(dim1=-2,dim2=-1).mean(-1)[...,None,None]
    return torch.linalg.solve(gram+ridge*eye,cross[...,None])[...,0]


def sse(w,gram,cross,energy):
    return energy-2*(w*cross).sum(-1)+(w[...,None,:]@gram@w[...,:,None])[...,0,0]


@torch.no_grad()
def train(model,pair,samples,features,repair,width):
    gram = torch.zeros(2,LAYERS,HEADS,width,width,dtype=torch.float64,device="cuda")
    cross = torch.zeros(2,LAYERS,HEADS,width,dtype=torch.float64,device="cuda")
    energy = torch.zeros(2,LAYERS,HEADS,dtype=torch.float64,device="cuda")
    tokens = [0,0]
    for i,(kind,seq,_) in enumerate(samples):
        # Records alternate text/symbols, so folds go by source pair and each fold holds both kinds.
        fold = (i//2)%2
        raw = prefill(model,seq)
        decoded,_ = roundtrip(pair,raw,seq)
        if i==0:
            same = repair(decoded,torch.zeros(LAYERS,HEADS,width,device="cuda"))
            assert all(torch.equal(x,y) for a,b in zip(same,decoded) for x,y in zip(a,b))
            del same
        for l in range(LAYERS):
            body = decoded[l][0][0,:,1:]
            x = features(body).double()
            y = (log_rms(raw[l][0][0,:,1:])-log_rms(body)).clamp(-1,1).double()
            gram[fold,l] += x.transpose(1,2)@x
            cross[fold,l] += (x*y[...,None]).sum(1)
            energy[fold,l] += y.square().sum(1)
        tokens[fold] += len(seq)-1
        del raw,decoded
        if i%6==5:
            print("fit",i+1,kind,flush=True)
    # A head keeps its correction only if each half, fitted alone, lowers the other half's error.
    halves = [solve(gram[f],cross[f]) for f in (0,1)]
    gain = torch.stack([1-sse(halves[f],gram[1-f],cross[1-f],energy[1-f])/energy[1-f].clamp_min(1e-30)
                        for f in (0,1)])
    keep = (gain>=KEEP).all(0)
    g,c,e = gram.sum(0),cross.sum(0),energy.sum(0)
    weights = solve(g,c)*keep[...,None]
    cells = sum(tokens)*LAYERS*HEADS
    stats = dict(heads=int(keep.sum()),cross_gain=[float(x.mean()) for x in gain],
                 train_before=float(e.sum())/cells,train_after=float(sse(weights,g,c,e).sum())/cells)
    assert torch.isfinite(weights).all()
    return weights.float(),stats


def serialize(obj):
    buf = io.BytesIO()
    torch.save(obj,buf)
    return buf.getvalue()


def restore(data):
    return torch.load(io.BytesIO(data),weights_only=True)


def magnitude(raw,kv):
    return sum(float((log_rms(raw[l][0][0,:,1:])-log_rms(kv[l][0][0,:,1:])).square().sum()) for l in range(LAYERS))


def tally(row,x):
    row["tokens"] += int(x.sum())
    row["spans"] += int(x.all(1).sum())
    row["opening"] += int(x[:,:8].all(1).sum())
    row["late"] += int(x[:,64:].all(1).sum())


@torch.no_grad()
def evaluate(model,tok,original,variant,repair,weights,held):
    report = {}
    for kind in ("text","symbols"):
        rows = [r for r in held if r[0]==kind]
        full = dict(spans=0,tokens=0,opening=0,late=0)
        arms = {a:dict(spans=0,tokens=0,opening=0,late=0,kl=0.,mse=0.,wire=0,decode=0.) for a in ("control","surface")}
        cells = 0
        for _,seq,tags in rows:
            raw = prefill(model,seq)
            req = request(tok,tags)
            prior = score(model,raw,req)
            gold = prior.argmax(-1)
            valid = (gold==req[-1]).view(Q,T)
            tally(full,valid)
            info = dict(input_ids=torch.tensor([seq],device="cuda"))
            sent = serialize(original[0].compress(raw,[],info))
            assert serialize(variant[0].compress(raw,[],info))==sent
            out = {}
            for name,runner in (("control",original[1]),("surface",variant[1])):
                torch.cuda.synchronize()
                begin = time.monotonic()
                out[name] = runner.decompress(restore(sent))
                torch.cuda.synchronize()
                arms[name]["decode"] = max(arms[name]["decode"],time.monotonic()-begin)
            check = repair(out["control"],weights)
            assert all(torch.equal(x,y) for a,b in zip(check,out["surface"]) for x,y in zip(a,b))
            del check
            cells += LAYERS*HEADS*(len(seq)-1)
            for name,kv in out.items():
                m = arms[name]
                lp = score(model,kv,req)
                kl = (prior.exp()*(prior-lp)).sum(-1)
                assert torch.isfinite(kl).all()
                tally(m,valid & (lp.argmax(-1)==gold).view(Q,T))
                m["kl"] += float(kl.mean())/len(rows)
                m["mse"] += magnitude(raw,kv)
                m["wire"] += len(sent)
            del raw,out,prior,lp,kv
        for m in arms.values():
            m["mse"] /= cells
            m["ratio"] = N*147456*len(rows)/m["wire"]
        report[kind] = dict(documents=len(rows),cells=cells,full=full,**arms)
        print(kind,report[kind],flush=True)
    return report


def summary(report):
    cells = sum(v["cells"] for v in report.values())
    docs = sum(v["documents"] for v in report.values())
    result = {}
    for a in ("control","surface"):
        result[a] = dict(mse=sum(v[a]["mse"]*v["cells"] for v in report.values())/cells,
                         kl=sum(v[a]["kl"]*v["documents"] for v in report.values())/docs,
                         spans=sum(v[a]["spans"] for v in report.values()),
                         tokens=sum(v[a]["tokens"] for v in report.values()),
                         wire=sum(v[a]["wire"] for v in report.values()))
    result["magnitude_gain"] = 1-result["surface"]["mse"]/result["control"]["mse"]
    return result


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    assert hashlib.sha256((SRC/"assets.pt").read_bytes()).hexdigest()==ASSET
    compile(build(),"compress.py","exec")
    features,repair,width = surface()
    model,tok = load()
    versions = [p._version for p in model.parameters()]
    docs = clean_data(tok,900,19,641)
    assert len(docs)==FIT+HOLD
    corpus = hashlib.sha256(str(docs).encode()).hexdigest()
    original = get_codecs(SRC,model,tok)
    weights,stats = train(model,original,docs[:FIT],features,repair,width)
    print("fitted",stats,flush=True)
    hashes = save(weights)
    print("packed",hashes,corpus,flush=True)
    variant = get_codecs(DEST,model,tok)
    stored = torch.load(DEST/"assets.pt",map_location="cpu",weights_only=True)[0]["surface"].float().cuda()
    report = evaluate(model,tok,original,variant,repair,stored,docs[FIT:])
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions and all(p.grad is None for p in model.parameters())
    total = summary(report)
    passed = (total["surface"]["mse"]<total["control"]["mse"] and total["surface"]["kl"]<total["control"]["kl"]
              and all(v["surface"]["spans"]>=v["control"]["spans"] and v["surface"]["ratio"]>200
                      for v in report.values()))
    meta = dict(hashes=hashes,control=dict(code=CODE,assets=ASSET,budget=593),corpus=corpus,
                split=dict(fit=FIT,held=HOLD),fit=stats,report=report,total=total,passed=passed,
                gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()/2**30,
                seconds=time.monotonic()-start)
    OUT.mkdir(exist_ok=True)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
