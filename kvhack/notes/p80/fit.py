"""Learn context-dependent late-block residual coding, with no change to any decoded symbol."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import OUT,N,harness
from notes.p55.train import get_codecs
from notes.p61.clean import clean_data
from notes.p61.prompts import load
from notes.p77.fit import build as parent,evaluate,HOLD
from notes.p77.transfer import verify,PACK,NEW
from notes.p80.lifting import context,lift

CAL = 16
DEST = Path("corrected")


def build():
    code = parent()
    extra = Path("notes/p80/lifting.py").read_bytes()
    assert extra.startswith(b"import torch") and hashlib.sha256(code).hexdigest()==NEW
    code = code.replace(b"class KVCompressor(Frozen):",b"class Predictive(Frozen):")
    return code+b"\n\n"+extra[len(b"import torch"):]+b"\n\n"+Path("notes/p80/extend.py.in").read_bytes()


def save(mats):
    code = build()
    raw = torch.load(PACK/"assets.pt",weights_only=True,map_location="cpu")
    raw[0]["lifting"] = tuple((w.cpu(),s.cpu()) for w,s in mats)
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    torch.save(raw,DEST/"assets.pt")
    blob = (DEST/"assets.pt").read_bytes()
    assert len(code)<=1<<20 and len(blob)<=100<<20
    return dict(code=hashlib.sha256(code).hexdigest(),code_bytes=len(code),
                assets=hashlib.sha256(blob).hexdigest(),asset_bytes=len(blob))


def fit(model,enc,data):
    stats = [(torch.zeros(3072,3072,device="cuda"),torch.zeros(3072,1536,device="cuda")) for _ in range(2)]
    for i,(_,seq,_) in enumerate(data):
        raw = prefill(model,seq)
        q,_ = enc.quantized(enc.analyze(raw),N)
        late = q[1536:].T
        for d,(xx,xy) in enumerate(stats,1):
            z = context(late,d)
            y = late[d::2*d].float()
            assert len(z)==len(y)
            xx.addmm_(z.T,z)
            xy.addmm_(z.T,y)
        del raw,q,late,z,y
        if i%5==0:
            print("train",i,flush=True)
    result = []
    for xx,xy in stats:
        xx.diagonal().add_(xx.diagonal().mean()*.045)
        w = torch.linalg.solve(xx,xy)
        assert torch.isfinite(w).all() and 3072*31*110<2**24
        scale = 2.**((w.abs().amax(0).clamp_min(1e-6)/110.).log2().ceil())
        values = (w/scale).round().clamp(-110,110).to(torch.int8).contiguous()
        result.append((values,scale.contiguous()))
    return tuple(result)


def parity(mats):
    torch.manual_seed(801)
    checks = []
    for n in (4096,4097,4098,4099,8192,16383,16384):
        x = torch.randint(-61,62,(3072,n-1),dtype=torch.int32,device="cuda")
        backup = x.clone()
        coded = lift(x,mats)
        assert torch.equal(x,backup) and torch.equal(coded[:1536],x[:1536])
        assert torch.equal(coded[1536:,::4],x[1536:,::4])
        assert torch.equal(lift(coded,mats,inverse=True),x)
        for d in (1,2):
            f = context(x[1536:].T,d)
            ids = torch.arange(d,n-1,2*d,device="cuda")
            z = x[1536:].T.float().clamp(-31,31)
            assert torch.equal(z[ids-d],f[:,:1536])
            right = torch.cat((z,torch.zeros(d,1536,device=z.device)),0)
            assert torch.equal(right[ids+d],f[:,1536:])
        checks.append(n)
        del x,backup,coded,z,f,right
    return checks


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    verify()
    compile(build(),"compress.py","exec")
    model,tok = load()
    versions = [p._version for p in model.parameters()]
    data = clean_data(tok,1840,CAL+HOLD,801)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    original = get_codecs(PACK,model,tok)
    mats = fit(model,original[0],data[:2*CAL])
    checks = parity(mats)
    hashes = save(mats)
    print("packed",hashes,checks,flush=True)
    pairs = dict(control=original,dual=get_codecs(DEST,model,tok))
    report = evaluate(model,pairs,data[2*CAL:])
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions
    def total(arm):
        return sum(r[arm]["wire"] for r in report.values())
    saving = 1-total("dual")/total("control")
    meta = dict(hashes=hashes,corpus=corpus,parity=checks,report=report,saving=saving,passed=saving>=.02,
                gpu=torch.cuda.get_device_name(),seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()/2**30)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("saved",saving,flush=True)


if __name__=="__main__":
    main()
