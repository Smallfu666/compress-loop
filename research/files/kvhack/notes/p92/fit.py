"""Choose a readout by full-context teaching loss and verify it against two frozen estimators."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import N,OUT,REV,harness,score
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p86.replay import PACK as SRC,NEW as CODE,FIXED as ASSET,digest
from notes.p82.replay import PACK as ALT,digest as digest_alt
from notes.p86.fit import build as allocator
from notes.p61 import prompts
from notes.p61.clean import clean_data
from notes.p75 import facts
from tools.sens import wikitext_segments

DEST = Path("corrected")
COUNT = 6


def build():
    code = allocator()
    assert hashlib.sha256(code).hexdigest()==CODE and code==(SRC/"compress.py").read_bytes()
    return (code.replace(b"class KVCompressor(Readout):",b"class Allocator(Readout):")
            +b"\n\n"+Path("notes/p92/select.py.in").read_bytes())


def stage():
    code = build()
    compile(code,"compress.py","exec")
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    shutil.copyfile(SRC/"assets.pt",DEST/"assets.pt")
    data = (DEST/"assets.pt").read_bytes()
    assert hashlib.sha256(data).hexdigest()==ASSET and len(data)<=100<<20 and len(code)<=1<<20
    return dict(code=hashlib.sha256(code).hexdigest(),assets=ASSET,code_bytes=len(code),asset_bytes=len(data))


def trial(model,pair,seq):
    n = len(seq)
    harness.ST.update(mode="prefill",W=256,queries={},masks={})
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    assert not torch.is_grad_enabled()
    kv = prefill(model,seq)
    queries = [harness.ST["queries"][i] for i in range(36)]
    info = dict(input_ids=torch.tensor([seq],device="cuda"),query_window=256,context_length=n)
    torch.cuda.synchronize()
    t = time.monotonic()
    obj,wire = transmit(pair[0].compress(kv,queries,info))
    torch.cuda.synchronize()
    end = time.monotonic()
    got = pair[1].decompress(obj)
    torch.cuda.synchronize()
    dt = time.monotonic()-tick
    meta = dict(n=n,raw=147456*n,wire=wire,ratio=147456*n/wire,
                prefill=t-tick,encode=end-t,elapsed=dt,peak=torch.cuda.max_memory_allocated()/2**30)
    print("check",meta,flush=True)
    assert len(got)==36 and all(x.shape==(1,8,n,128) and x.dtype==torch.bfloat16 and torch.isfinite(x).all()
                                for p in got for x in p)
    assert obj[0] in (0,1)
    return kv,obj,got,meta,queries,info


def equal(a,b):
    assert type(a)==type(b)
    if torch.is_tensor(a):
        assert a.dtype==b.dtype and torch.equal(a,b)
    elif isinstance(a,(list,tuple,dict)):
        assert len(a)==len(b)
        for k in (a if isinstance(a,dict) else range(len(a))):
            equal(a[k],b[k])
    else:
        assert a==b


@torch.no_grad()
def main():
    tick = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    digest()
    digest_alt()
    hashes = stage()
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    state = [(w._version,w.requires_grad) for w in model.parameters()]
    pair = get_codecs(DEST,model,tok)
    fixed = [get_codecs(x,model,tok) for x in (ALT,SRC)]
    records = []
    for n in (4096,16384):
        seq = wikitext_segments(tok,7,n)[-1]
        kv,obj,got,meta,queries,info = trial(model,pair,seq)
        records.append(meta)
        del kv,obj,got,queries,info
        harness.check_hooks(model)
    data = clean_data(tok,2690,COUNT,921)+facts.examples(tok,COUNT,922)
    assert len({tuple(d[1]) for d in data})==3*COUNT
    report = {}
    selected = []
    for kind,seq,tags in data:
        kv,obj,got,meta,queries,info = trial(model,pair,seq)
        records.append(meta)
        which,stored = obj
        selected.append(which)
        source = facts if kind=="facts" else prompts
        req = source.request(tok,tags)
        teacher = score(model,kv,req)
        valid = (teacher.argmax(-1)==req[-1]).view(-1,source.T)
        row = report.setdefault(kind,dict(full=0,chosen=[0,0]))
        row["full"] += int(valid.all(1).sum())
        row["chosen"][which] += 1
        for i,name in enumerate(("static","adaptive","selected")):
            if i<2:
                enc,dec = fixed[i]
                packet,wire = transmit(enc.compress(kv,[q[:,:,-enc.query_window:] for q in queries],info))
                actual = dec.decompress(packet)
                if i==which:
                    equal(stored,packet)
                    equal(got,actual)
                del packet
            else:
                actual,wire = got,meta["wire"]
            lp = score(model,actual,req)
            kl = (teacher.exp()*(teacher-lp)).sum(-1)
            assert torch.isfinite(kl).all()
            ok = (lp.argmax(-1)==req[-1]).view(-1,source.T) & valid
            m = row.setdefault(name,dict(spans=0,tokens=0,kl=0.,wire=0))
            m["spans"] += int(ok.all(1).sum())
            m["tokens"] += int(ok.sum())
            m["kl"] += float(kl.mean())/COUNT
            m["wire"] += wire
            m["ratio"] = N*147456*COUNT/m["wire"]
            del actual,lp
        del kv,obj,got,queries,info,teacher,stored
        print(kind,which,row["selected"]["spans"],flush=True)
        harness.check_hooks(model)
        assert [(w._version,w.requires_grad) for w in model.parameters()]==state
    def diff(key):
        return sum(2*v["selected"][key]-v["static"][key]-v["adaptive"][key] for v in report.values())
    peak,worst = max(r["peak"] for r in records),max(r["elapsed"] for r in records)
    f = report["facts"]
    passed = (set(selected)=={0,1} and diff("kl")<=0 and diff("spans")>=0
              and f["selected"]["spans"]>=min(f["static"]["spans"],f["adaptive"]["spans"])
              and peak<=29 and worst<60 and all(v["selected"]["ratio"]>200 for v in report.values()))
    summary = dict(hashes=hashes,report=report,corpus=hashlib.sha256(str(data).encode()).hexdigest(),
                   records=records,peak=peak,worst=worst,gpu=torch.cuda.get_device_name(),
                   seconds=time.monotonic()-tick,passed=passed)
    (OUT/"fit.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
