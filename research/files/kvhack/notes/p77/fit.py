"""A lossless predictor with integer actions in one stream, measured on actual archives."""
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
from notes.p56.fit import transmit
from notes.p60.basis import SRC,ASSET,CODE,control
from notes.p61.clean import clean_data
from notes.p61.prompts import load
from notes.p77.filter import features_late,predict

CAL,HOLD = 16,6
DEST = Path("corrected")


def build():
    code = control(593)
    f = Path("notes/p77/filter.py").read_bytes()
    assert f.startswith(b"import torch\n") and hashlib.sha256(code).hexdigest()==CODE
    return code.replace(b"class KVCompressor(Residual):",b"class Frozen(Residual):")+f[len(b"import torch\n"):]+Path("notes/p77/extend.py.in").read_bytes()


def stage(weights):
    code = build()
    raw = torch.load(SRC/"assets.pt",weights_only=True,map_location="cpu")
    raw[0]["integer"] = tuple(w.cpu() for w in weights)
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    torch.save(raw,DEST/"assets.pt")
    fixed = (DEST/"assets.pt").read_bytes()
    assert len(fixed)<=100<<20 and len(code)<=1<<20
    return dict(code=hashlib.sha256(code).hexdigest(),assets=hashlib.sha256(fixed).hexdigest(),
                code_bytes=len(code),asset_bytes=len(fixed))


def fit(model,enc,data):
    xx = torch.zeros(4608,4608,device="cuda")
    xy = torch.zeros(4608,1536,device="cuda")
    for i,(_,seq,_) in enumerate(data):
        kv = prefill(model,seq)
        q,_ = enc.quantized(enc.analyze(kv),N)
        x = features_late(q)
        xx.addmm_(x.T,x)
        xy.addmm_(x.T,q[:1536].T.float())
        if i%4==0:
            print("fit",i,flush=True)
        del kv,q,x
    xx.diagonal().add_(xx.diagonal().mean()*.025)
    w = torch.linalg.solve(xx,xy)
    assert torch.isfinite(w).all()
    scale = 2.**((w.abs().amax(0).clamp_min(1e-6)/110.).log2().ceil())
    packed = (w/scale).round().clamp(-110,110).to(torch.int8).contiguous()
    assert 4608*31*110 < 2**24
    return packed,scale.contiguous()


def evaluate(model,pairs,data):
    report = {}
    for kind,seq,_ in data:
        kv = prefill(model,seq)
        rec = report.setdefault(kind,{k:dict(wire=0,worst=0.) for k in pairs})
        for name,(enc,dec) in pairs.items():
            torch.cuda.synchronize()
            start = time.monotonic()
            pack,wire = transmit(enc.compress(kv,[],{}))
            decoded = dec.decompress(pack)
            torch.cuda.synchronize()
            seconds = time.monotonic()-start
            q = dec.symbols(pack[0])
            if name=="control":
                ref,original,symbols = pack,decoded,q
            else:
                assert pack[0][1]==ref[0][1] and torch.equal(pack[0][2],ref[0][2])
                assert all(torch.equal(x,y) for x,y in zip(pack[1],ref[1]))
                assert torch.equal(q.int(),symbols.int())
                assert all(torch.equal(x,y) for a,b in zip(original,decoded) for x,y in zip(a,b))
            rec[name]["wire"] += wire
            rec[name]["worst"] = max(seconds,rec[name]["worst"])
        del kv,ref,original,pack,decoded
        print(kind,rec,flush=True)
    for stats in report.values():
        for row in stats.values():
            row["ratio"] = 147456*N*HOLD/row["wire"]
    return report


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    assert hashlib.sha256((SRC/"assets.pt").read_bytes()).hexdigest()==ASSET
    compile(build(),"compress.py","exec")
    model,tok = load()
    versions = [p._version for p in model.parameters()]
    data = clean_data(tok,1690,CAL+HOLD,771)
    sha = hashlib.sha256(str(data).encode()).hexdigest()
    original = get_codecs(SRC,model,tok)
    hashes = stage(fit(model,original[0],data[:2*CAL]))
    print("packed",hashes,sha,flush=True)
    report = evaluate(model,dict(control=original,dual=get_codecs(DEST,model,tok)),data[2*CAL:])
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions
    def total(name):
        return sum(r[name]["wire"] for r in report.values())
    saving = 1-total("dual")/total("control")
    meta = dict(corpus=sha,hashes=hashes,report=report,saving=saving,passed=saving>=.05,
                gpu=torch.cuda.get_device_name(),seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated()/2**30)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("saved",saving,flush=True)


if __name__=="__main__":
    main()
