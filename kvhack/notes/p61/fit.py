"""Distill answer competition into two fixed gains for each key or value head."""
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
from notes.p56.fit import transmit
from notes.p60.basis import control, ASSET
from notes.p61.prompts import load, data, request, T, Q
from notes.p61.gains import apply_gains

ROOT = Path.cwd().parents[1]
SRC = ROOT/"p60-352/kvhack/baseline"
CODE = "5a98c449e4f7ca7a5854169f85b5d416d8a9b032ea1b737b98cf95180e186a34"
DEST = Path("corrected")
CAL,HOLD = 12,7


def build():
    code = control(352)
    assert (SRC/"compress.py").read_bytes()==code and hashlib.sha256(code).hexdigest()==CODE
    header = b"import torch\nfrom solutions.v51 import rope, rope_cos_sin\n"
    gains = Path("notes/p61/gains.py").read_bytes()
    assert gains.startswith(header)
    return (code.replace(b"class KVCompressor(Residual):",b"class Frozen(Residual):")
            +gains[len(header):]+Path("notes/p61/gains.py.in").read_bytes())


def save(gains):
    blob = build()
    raw = torch.load(SRC/"assets.pt",map_location="cpu",weights_only=True)
    raw[0]["gains"] = gains.detach().cpu()
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(blob)
    torch.save(raw,DEST/"assets.pt")
    asset = (DEST/"assets.pt").read_bytes()
    assert len(asset)<=100<<20 and len(blob)<=1<<20
    return dict(code=hashlib.sha256(blob).hexdigest(),assets=hashlib.sha256(asset).hexdigest(),
                code_bytes=len(blob),asset_bytes=len(asset))


def train(model,tok,pair,samples):
    gains = torch.zeros(36,2,8,2,device="cuda",requires_grad=True)
    opt = torch.optim.AdamW([gains],lr=.004,weight_decay=.02)
    torch.manual_seed(61)
    for epoch in range(2):
        for i,j in enumerate(torch.randperm(len(samples)).tolist()):
            kind,seq,tags = samples[j]
            req = request(tok,tags)
            with torch.no_grad():
                raw = prefill(model,seq)
                teacher = score(model,raw,req)
                valid = teacher.argmax(-1)==req[-1]
                decoded,_ = roundtrip(pair,raw,seq)
                del raw
                if epoch==0 and i==0:
                    same = apply_gains(decoded,gains)
                    assert all(torch.equal(x,y) for a,b in zip(same,decoded) for x,y in zip(a,b))
                    del same
            opt.zero_grad(set_to_none=True)
            lp = score(model,apply_gains(decoded,gains),req)
            kl = (teacher.exp()*(teacher-lp)).sum(-1)
            nll = -lp[torch.arange(len(lp),device="cuda"),req[-1]]
            # Avoid pressuring the student to imitate text the full-cache teacher did not retrieve.
            mimic = (valid*nll).sum()/valid.sum().clamp_min(1)
            loss = kl.mean()+.50*mimic+.10*gains.square().mean()
            assert loss.isfinite()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([gains],.5,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                gains.clamp_(-.10,.10)
            if i%6==0:
                print("step",epoch,i,kind,float(loss.detach()),float(gains.detach().abs().max()),flush=True)
            del decoded,teacher,lp,loss,mimic,kl,nll
    return gains.detach()


@torch.no_grad()
def evaluate(model,tok,original,variant,gains,held,exhaustive=False):
    results = {}
    for kind in ("text","symbols"):
        totals = {a:dict(spans=0,tokens=0,opening=0,late=0,kl=0.,wire=0) for a in ("control","dual")}
        full = dict(spans=0,tokens=0,opening=0,late=0)
        def tally(row,x):
            row["tokens"] += int(x.sum())
            row["spans"] += int(x.all(1).sum())
            row["opening"] += int(x[:,:8].all(1).sum())
            row["late"] += int(x[:,64:].all(1).sum())
        for i,(shard,seq,tags) in enumerate(held):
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
            assert all(torch.equal(a,b) for a,b in zip(obj[1],other[1]))
            decoded = original[1].decompress(obj)
            corrected = variant[1].decompress(other)
            if i<2 or exhaustive:
                verify = apply_gains(decoded,gains)
                assert all(torch.equal(x,y) for ax,ay in zip(verify,corrected) for x,y in zip(ax,ay))
                del verify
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
    compile(build(),"compress.py","exec")
    model,tok = load()
    docs = data(tok,530,CAL+HOLD,611)
    corpus = hashlib.sha256(str(docs).encode()).hexdigest()
    versions = [p._version for p in model.parameters()]
    original = get_codecs(SRC,model,tok)
    gains = train(model,tok,original,docs[:2*CAL])
    assert torch.isfinite(gains).all()
    hashes = save(gains)
    print("packed",hashes,corpus,flush=True)
    variant = get_codecs(DEST,model,tok)
    report = evaluate(model,tok,original,variant,gains,docs[2*CAL:])
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions and all(p.grad is None for p in model.parameters())
    def delta(k):
        return sum(v["dual"][k]-v["control"][k] for v in report.values())
    passed = (delta("kl")<=0 and delta("tokens")>0 and delta("spans")>0
              and all(v["dual"]["ratio"]>200 for v in report.values()))
    meta = dict(hashes=hashes,corpus=corpus,report=report,passed=passed,gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
