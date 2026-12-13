"""Independent estimates of output-sensitive error energy, with all position indices charged."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import OUT,N,harness,score
from notes.p55.train import get_codecs,roundtrip
from notes.p56.fit import transmit
from notes.p60.basis import SRC
from notes.p61 import prompts
from notes.p61.clean import clean_data
from notes.p75 import facts
from notes.p77.fit import build as parent
from notes.p77.transfer import PACK,NEW,verify

CAL,HOLD = 10,6
DEST = Path("corrected")


def build():
    base = parent()
    assert hashlib.sha256(base).hexdigest()==NEW
    return base.replace(b"class KVCompressor(Frozen):",b"class Predictive(Frozen):")+Path("notes/p81/patch.py.in").read_bytes()


def save(metric):
    code = build()
    raw = torch.load(PACK/"assets.pt",weights_only=True,map_location="cpu")
    raw[0]["salience"] = tuple(t.cpu() for t in metric)
    DEST.mkdir()
    torch.save(raw,DEST/"assets.pt")
    (DEST/"compress.py").write_bytes(code)
    asset = (DEST/"assets.pt").read_bytes()
    assert len(code)<1<<20 and len(asset)<100<<20
    return dict(code=hashlib.sha256(code).hexdigest(),code_bytes=len(code),
                assets=hashlib.sha256(asset).hexdigest(),asset_bytes=len(asset))


def fit(model,tok,pair,data):
    g = torch.zeros((72,8,128,128),device="cuda")
    for i,(kind,seq,tags) in enumerate(data):
        source = facts if kind=="facts" else prompts
        req = source.request(tok,tags)
        with torch.no_grad():
            raw = prefill(model,seq)
            teacher = score(model,raw,req)
            dec,_ = roundtrip(pair,raw,seq)
        for item in dec:
            for t in item:
                t.requires_grad_(True)
        lp = score(model,dec,req)
        kl = (teacher.exp()*(teacher-lp)).sum(-1)
        assert torch.isfinite(kl).all()
        kl.mean().backward()
        with torch.no_grad():
            sample = torch.empty_like(g)
            energy = torch.zeros((),device="cuda")
            for l,(base,modified) in enumerate(zip(raw,dec)):
                for j,(x,y) in enumerate(zip(base,modified)):
                    grad = y.grad[0,:,1:].float()
                    diff = x[0,:,1:].float()-y[0,:,1:].float()
                    sample[2*l+j] = grad.transpose(1,2) @ grad
                    energy += (grad*diff).square().sum()
            g.add_(sample/energy.clamp_min(1e-12))
            if i%5==0:
                print("fit",i,kind,float(kl.mean()),float(energy),flush=True)
        del raw,dec,lp,kl,teacher,sample
    g /= len(data)
    d,u = torch.linalg.eigh(g)
    axes = (u[...,-16:]*d[...,-16:].clamp_min(0).sqrt()[...,None,:]).contiguous()
    diagonal = (g.diagonal(dim1=-2,dim2=-1)-axes.square().sum(-1)).clamp_min(0).contiguous()
    assert torch.isfinite(axes).all() and torch.isfinite(diagonal).all()
    return axes,diagonal


def check(packed,original,corrected):
    ids,scale,byte = packed[1]
    n = packed[0][0][0]
    assert n==N and byte.shape==(len(ids),64) and len(ids)==len(scale)>0
    assert ids.dtype==torch.int32 and scale.dtype==torch.float16 and byte.dtype==torch.uint8
    assert (ids[1:]>ids[:-1]).all() and ids.min()>0 and ids.max()<576*n and ((ids%n)>0).all()
    q = byte.long()
    symbols = torch.stack((q%16,q//16),-1).reshape(len(ids),128)
    assert symbols.max()<=14 and torch.isfinite(scale).all()
    delta = ((symbols.float()-7)*scale[:,None].float()).cuda()
    old = torch.stack([x[0] for pair in original for x in pair]).reshape(-1,128)
    ix = ids.long().cuda()
    old[ix] = (old[ix].float()+delta).bfloat16()
    other = torch.stack([x[0] for pair in corrected for x in pair]).reshape(-1,128)
    assert torch.equal(old,other)


@torch.no_grad()
def evaluate(model,tok,pair,variant,data):
    report = {}
    for i,(kind,seq,tags) in enumerate(data):
        src = facts if kind=="facts" else prompts
        req = src.request(tok,tags)
        raw = prefill(model,seq)
        teacher = score(model,raw,req)
        ok = (teacher.argmax(-1)==req[-1]).view(src.Q,src.T)
        record = report.setdefault(kind,dict(full=0,repairs=0))
        record["full"] += int(ok.all(1).sum())
        original,cost = roundtrip(pair,raw,seq)
        torch.cuda.synchronize()
        tick = time.monotonic()
        packet,wire = transmit(variant[0].compress(raw,[],{}))
        fixed = variant[1].decompress(packet)
        torch.cuda.synchronize()
        elapsed = time.monotonic()-tick
        check(packet,original,fixed)
        record["repairs"] += len(packet[1][0])
        for name,kv,b in (("control",original,cost),("dual",fixed,wire)):
            lp = score(model,kv,req)
            kl = (teacher.exp()*(teacher-lp)).sum(-1)
            assert torch.isfinite(kl).all()
            same = ok & (lp.argmax(-1)==req[-1]).view(src.Q,src.T)
            row = record.setdefault(name,dict(wire=0,kl=0.,tokens=0,spans=0))
            row["wire"] += b
            row["ratio"] = N*147456*HOLD/row["wire"]
            row["kl"] += float(kl.mean())/HOLD
            row["tokens"] += int(same.sum())
            row["spans"] += int(same.all(1).sum())
        record["worst"] = max(record.get("worst",0),elapsed)
        del raw,original,fixed,lp,teacher,kv
        print("held",i,kind,record["dual"]["spans"],flush=True)
    return report


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    verify()
    compile(build(),"compress.py","exec")
    model,tok = prompts.load()
    versions = [w._version for w in model.parameters()]
    docs = clean_data(tok,1910,CAL+HOLD,811)
    qa = facts.examples(tok,CAL+HOLD,812)
    train = docs[:2*CAL]+qa[:CAL]
    test = docs[2*CAL:]+qa[CAL:]
    assert len({tuple(s) for _,s,_ in train+test})==3*(CAL+HOLD)
    digest = hashlib.sha256(str(train+test).encode()).hexdigest()
    pair = get_codecs(SRC,model,tok)
    metric = fit(model,tok,pair,train)
    hashes = save(metric)
    print("packed",hashes,digest,flush=True)
    report = evaluate(model,tok,pair,get_codecs(DEST,model,tok),test)
    harness.check_hooks(model)
    assert [w._version for w in model.parameters()]==versions and all(w.grad is None for w in model.parameters())
    def delta(k):
        return sum(r["dual"][k]-r["control"][k] for r in report.values())
    passed = (delta("kl")<0 and delta("spans")>=0 and report["facts"]["dual"]["spans"]>=report["facts"]["control"]["spans"]
              and all(r["dual"]["ratio"]>200 for r in report.values()))
    meta = dict(corpus=digest,hashes=hashes,report=report,passed=passed,gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(report,passed,flush=True)


if __name__=="__main__":
    main()
