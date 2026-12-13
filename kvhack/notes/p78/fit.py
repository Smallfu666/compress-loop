"""Test prefix-only response gradients with the full harness adapter and ordinary model state."""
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
from notes.p60.basis import control,ASSET
from notes.p61 import prompts
from notes.p61.fit import SRC,CODE
from notes.p61.clean import clean_data
from notes.p75 import facts
from tools.sens import wikitext_segments

DEST = Path("corrected")
COUNT = 6


def build():
    code = control(352)
    assert hashlib.sha256(code).hexdigest()==CODE and code==(SRC/"compress.py").read_bytes()
    return (code.replace(b"class KVCompressor(Residual):",b"class Frozen(Residual):")
            +b"\n\nimport transformers\n"+Path("notes/p78/echo.py.in").read_bytes())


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
    harness.ST.update(mode="prefill",W=64,queries={},masks={})
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    assert not torch.is_grad_enabled()
    kv = prefill(model,seq)
    queries = [harness.ST["queries"][i] for i in range(36)]
    info = dict(input_ids=torch.tensor([seq],device="cuda"),query_window=64,context_length=n)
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
    ids,values = obj[1]
    assert ids.dtype==torch.int32 and values.dtype==torch.bfloat16 and values.shape==(len(ids),128)
    assert 0<=ids.min() and ids.max()<576*n and (ids[1:]>ids[:-1]).all() and (ids%n!=0).all()
    pieces = (n-1+3071)//3072
    assert len(ids)==sum(576*(((i+1)*(n-1))//pieces-(i*(n-1))//pieces)//8192 for i in range(pieces))
    return kv,obj,got,meta


def compare(orig,base,got,extra):
    ids,patch = extra
    off = ids.cuda().long()
    n = orig[0][0].shape[2]
    for l,((k,v),(a,b),(x,y)) in enumerate(zip(orig,base,got)):
        for j,(src,rec,actual) in enumerate(((k,a,x),(v,b,y))):
            take = (off//(8*n)==2*l+j)
            h,t = (off[take]//n)%8,off[take]%n
            expect = rec.clone()
            expect[0,h,t] = src[0,h,t]
            assert torch.equal(expect,actual) and torch.equal(patch.cuda()[take],src[0,h,t])


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    hashes = stage()
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    state = [(w._version,w.requires_grad) for w in model.parameters()]
    pair = get_codecs(DEST,model,tok)
    dec = harness.load_solution(str(SRC/"compress.py"),None,None)
    records = []
    for n in (4096,16384):
        seq = wikitext_segments(tok,6,n)[-1]
        with (torch.inference_mode() if n==4096 else torch.no_grad()):
            kv,obj,got,row = trial(model,pair,seq)
            records.append(row)
            del kv,obj,got
        harness.check_hooks(model)
    data = clean_data(tok,1980,COUNT,783)+facts.examples(tok,COUNT,784)
    assert len({tuple(d[1]) for d in data})==3*COUNT
    report = {}
    for kind,seq,tags in data:
        kv,obj,got,meta = trial(model,pair,seq)
        records.append(meta)
        base = dec.decompress(obj[0])
        compare(kv,base,got,obj[1])
        source = facts if kind=="facts" else prompts
        req = source.request(tok,tags)
        teacher = score(model,kv,req)
        valid = (teacher.argmax(-1)==req[-1]).view(-1,source.T)
        row = report.setdefault(kind,dict(full=0))
        row["full"] += int(valid.all(1).sum())
        del kv
        for name,actual,wire in (("coded",base,transmit(obj[0])[1]),("echo",got,meta["wire"])):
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
        del teacher,lp,actual,base,got,obj
        print(kind,row,flush=True)
        harness.check_hooks(model)
        assert [(w._version,w.requires_grad) for w in model.parameters()]==state
        assert all(w.grad is None for w in model.parameters())
    def diff(key):
        return sum(v["echo"][key]-v["coded"][key] for v in report.values())
    peak,worst = max(r["peak"] for r in records),max(r["elapsed"] for r in records)
    passed = (diff("kl")<0 and diff("spans")>=0 and report["facts"]["echo"]["spans"]>=report["facts"]["coded"]["spans"]
              and peak<=29 and worst<30 and all(r["ratio"]>200 for r in records))
    summary = dict(hashes=hashes,report=report,corpus=hashlib.sha256(str(data).encode()).hexdigest(),
                   records=records,peak=peak,worst=worst,gpu=torch.cuda.get_device_name(),
                   seconds=time.monotonic()-start,passed=passed)
    (OUT/"fit.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
