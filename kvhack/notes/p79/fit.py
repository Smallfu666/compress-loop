"""Use the measured symbol distribution of the reversible predictor to choose precision."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import N,OUT,harness,score
from notes.p55.train import get_codecs,roundtrip
from notes.p56.fit import transmit
from notes.p60.basis import SRC,ASSET,control
from notes.p61.fit import SRC as LOW
from notes.p61.clean import clean_data
from notes.p61 import prompts
from notes.p75 import facts
from notes.p77.transfer import PACK,FIXED,verify
from notes.p77.fit import build as source

HOLD = 6
CHOICES = {"quality":(SRC,609,200),"rate":(LOW,352,300)}


def code(name):
    original = source()
    assert original.count(b"class KVCompressor(Frozen):")==1
    variant = original.replace(b"class KVCompressor(Frozen):",b"class Predictive(Frozen):")
    tail = Path("notes/p79/closed.py.in").read_bytes()
    assert tail.count(b"budget = 609")==1
    return variant+tail.replace(b"budget = 609",b"budget = "+str(CHOICES[name][1]).encode())


def stage(name):
    folder = Path(name)
    folder.mkdir()
    blob = code(name)
    compile(blob,"compress.py","exec")
    (folder/"compress.py").write_bytes(blob)
    shutil.copyfile(PACK/"assets.pt",folder/"assets.pt")
    asset = (folder/"assets.pt").read_bytes()
    assert hashlib.sha256(asset).hexdigest()==FIXED and len(asset)<100<<20 and len(blob)<1<<20
    return dict(code=hashlib.sha256(blob).hexdigest(),code_bytes=len(blob),assets=FIXED,asset_bytes=len(asset))


def build():
    return code("quality")


@torch.no_grad()
def evaluate(model,tok,data,pairs):
    stats = {}
    for i,(kind,seq,tags) in enumerate(data):
        entry = stats.setdefault(kind,dict(full=0))
        src = facts if kind=="facts" else prompts
        raw = prefill(model,seq)
        req = src.request(tok,tags)
        prior = score(model,raw,req)
        valid = (prior.argmax(-1)==req[-1]).view(-1,src.T)
        entry["full"] += int(valid.all(1).sum())
        for name,(enc,dec) in pairs.items():
            torch.cuda.synchronize()
            tick = time.monotonic()
            obj,wire = transmit(enc.compress(raw,[],{}))
            kv = dec.decompress(obj)
            torch.cuda.synchronize()
            elapsed = time.monotonic()-tick
            if name in CHOICES:
                q = dec.symbols(obj[0])
                values = []
                for k,v,p in enc.analyze(raw):
                    key = (k/obj[0][1]).round()
                    val = ((v-(key*obj[0][1]) @ p)/obj[0][1]).round()
                    values.extend((key,val))
                assert torch.equal(q,torch.cat(values,1).T.int())
                del q,values
            lp = score(model,kv,req)
            kl = (prior.exp()*(prior-lp)).sum(-1)
            ok = valid & (lp.argmax(-1)==req[-1]).view(-1,src.T)
            assert kl.isfinite().all()
            m = entry.setdefault(name,dict(kl=0.,wire=0,step=0.,spans=0,tokens=0,worst=0.))
            m["wire"] += wire
            m["step"] += obj[0][1]/HOLD
            m["kl"] += float(kl.mean())/HOLD
            m["spans"] += int(ok.all(1).sum())
            m["tokens"] += int(ok.sum())
            m["worst"] = max(m["worst"],elapsed)
            m["ratio"] = 147456*N*HOLD/m["wire"]
            del kv,lp,obj
        print(i,kind,[entry[n]["spans"] for n in pairs],flush=True)
        del raw,prior
    return stats


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    verify()
    for folder,budget in ((SRC,593),(LOW,352)):
        assert (folder/"compress.py").read_bytes()==control(budget)
        assert hashlib.sha256((folder/"assets.pt").read_bytes()).hexdigest()==ASSET
    ids = {arm:stage(arm) for arm in CHOICES}
    model,tok = prompts.load()
    versions = [p._version for p in model.parameters()]
    data = clean_data(tok,1800,HOLD,791)+facts.examples(tok,HOLD,792)
    assert len({tuple(d[1]) for d in data})==3*HOLD
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    pairs = {}
    for name,(baseline,budget,floor) in CHOICES.items():
        pairs["base_"+name] = get_codecs(baseline,model,tok)
        pairs[name] = get_codecs(Path(name),model,tok)
    report = evaluate(model,tok,data,pairs)
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions
    passes = {}
    for arm,(_,_,floor) in CHOICES.items():
        base = "base_"+arm
        delta = lambda k: sum(v[arm][k]-v[base][k] for v in report.values())
        passes[arm] = (all(v[arm]["ratio"]>floor for v in report.values())
                       and delta("kl")<0 and delta("spans")>=0
                       and report["facts"][arm]["spans"]>=report["facts"][base]["spans"])
    if passes["quality"]:
        shutil.copytree("quality","corrected")
    meta = dict(hashes=ids["quality"],both=ids,corpus=corpus,report=report,passed=passes["quality"],passes=passes,
                seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()/2**30,gpu=torch.cuda.get_device_name())
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(ids,passes,flush=True)


if __name__=="__main__":
    main()
