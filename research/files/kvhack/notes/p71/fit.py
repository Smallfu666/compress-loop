"""Reconstruct first-half quantized latents relative to second-half received symbols."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import N,OUT,harness
from notes.p55.train import get_codecs
from notes.p60.basis import control,ASSET
from notes.p61.fit import SRC,CODE
from notes.p61.clean import clean_data
from notes.p61.prompts import load
from notes.p56.fit import transmit
from notes.p54.probe import score
from notes.p61.prompts import Q,T,request
HOLD = 8

CAL,D = 16,1536
DEST = Path("corrected")


def build():
    blob = control(352)
    assert (SRC/"compress.py").read_bytes()==blob and hashlib.sha256(blob).hexdigest()==CODE
    a = blob.index(b"    def quantized(")
    b = blob.index(b"    @torch.no_grad()",a)
    blob = blob[:a]+Path("notes/p71/reverse.py.in").read_bytes()+blob[b:]
    edits = [(b"        self.blocks = []",b'        self.blocks = []\n        self.reverse = [a.float() for a in raw[0]["reverse"]]'),
             (b"        sink = sink.cuda()",b"        coeff[:, :RK+RV] += self.predict(coeff[:, RK+RV:])\n        sink = sink.cuda()")]
    for old,new in edits:
        assert blob.count(old)==1
        blob = blob.replace(old,new)
    return blob


def stage(reverse):
    code = build()
    raw = torch.load(SRC/"assets.pt",map_location="cpu",weights_only=True)
    raw[0]["reverse"] = [t.cpu().contiguous() for t in reverse]
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    torch.save(raw,DEST/"assets.pt")
    fixed = (DEST/"assets.pt").read_bytes()
    assert len(fixed)<=100<<20 and len(code)<=1<<20
    return dict(code=hashlib.sha256(code).hexdigest(),assets=hashlib.sha256(fixed).hexdigest(),
                code_bytes=len(code),asset_bytes=len(fixed))


def variables(raw,enc):
    codes = enc.analyze(raw)
    q,step = enc.quantized(codes,N)
    x = q[D:].T.float()*step
    k,v,b = codes[0]
    return x,torch.cat((k,v-k@b),1)


@torch.no_grad()
def train(model,enc,samples):
    xx = torch.zeros(D,D,device="cuda")
    xy = torch.zeros_like(xx)
    mx,my = torch.zeros(2,D,device="cuda").unbind(0)
    for i,(_,seq,_) in enumerate(samples):
        raw = prefill(model,seq)
        x,y = variables(raw,enc)
        mx += x.mean(0)
        my += y.mean(0)
        xx.addmm_(x.T,x,alpha=1/(N-1))
        xy.addmm_(x.T,y,alpha=1/(N-1))
        if i%8==7:
            print("fit",i+1,flush=True)
        del raw,x,y
    count = len(samples)
    mx,my = mx/count,my/count
    xx = xx/count-mx[:,None]*mx[None]
    xy = xy/count-mx[:,None]*my[None]
    ridge = .03*xx.diagonal().mean()
    w = torch.linalg.solve(xx+ridge*torch.eye(D,device="cuda"),xy).half()
    assert torch.isfinite(w).all()
    return w,mx,my


@torch.no_grad()
def contribution(model,enc,dec,samples):
    energy = {"text":[0.,0.],"symbols":[0.,0.]}
    for kind,seq,_ in samples:
        raw = prefill(model,seq)
        codes = enc.analyze(raw)
        q,step = enc.quantized(codes,N)
        # The predictor receives exactly the quantized later coordinates of this new packet.
        pred = dec.predict(q[1536:].T.float()*step)
        k,v,b = codes[0]
        target = torch.cat((k,v-k@b),1)
        energy[kind][0] += float((target-dec.reverse[2]).square().sum())
        energy[kind][1] += float((target-pred).square().sum())
        del raw,codes,q,pred,target,k,v
    return {k:1-v/u for k,(u,v) in energy.items()}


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
    data = clean_data(tok,1360,CAL+HOLD,711)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    base = get_codecs(SRC,model,tok)
    hashes = stage(train(model,base[0],data[:2*CAL]))
    print("packed",hashes,corpus,flush=True)
    pairs = dict(control=base,dual=get_codecs(DEST,model,tok))
    capture = contribution(model,*pairs["dual"],data[2*CAL:])
    print("capture",capture,flush=True)
    report = evaluate(model,tok,pairs,data[2*CAL:])
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions and all(p.grad is None for p in model.parameters())
    def delta(k):
        return sum(v["dual"][k]-v["control"][k] for v in report.values())
    passed = (delta("kl")<0 and delta("spans")>=0 and min(capture.values())>0
              and all(v["dual"]["ratio"]>300 for v in report.values()))
    meta = dict(capture=capture,hashes=hashes,corpus=corpus,report=report,passed=passed,gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
