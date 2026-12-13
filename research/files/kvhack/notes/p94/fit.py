"""Authorize only independently reconstructed, fully billed binary correction streams."""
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
from notes.p82.replay import PACK as SRC,NEW as CODE,FIXED as ASSET,digest
from notes.p82.fit import build as allocator
from notes.p61 import prompts
from notes.p61.clean import clean_data
from notes.p75 import facts
from tools.sens import wikitext_segments

DEST = Path("corrected")
COUNT = 6


def build():
    code = allocator()
    assert hashlib.sha256(code).hexdigest()==CODE and code==(SRC/"compress.py").read_bytes()
    return (code.replace(b"class KVCompressor(Predictive):",b"class Readout(Predictive):")
            +b"\n\n"+Path("notes/p94/patch.py.in").read_bytes())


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
    harness.ST.update(mode="prefill",W=128,queries={},masks={})
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    assert not torch.is_grad_enabled()
    kv = prefill(model,seq)
    queries = [harness.ST["queries"][i] for i in range(36)]
    info = dict(input_ids=torch.tensor([seq],device="cuda"),query_window=128,context_length=n)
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
    idx,scale,bits = obj[1]
    size = 288*(n-1)//1000
    assert idx.shape==(size,) and idx.dtype==torch.int32 and bool((idx[1:]>idx[:-1]).all())
    assert scale.shape==(size,2) and scale.dtype==torch.float16 and torch.isfinite(scale).all()
    assert bits.shape==(size,2,16) and bits.dtype==torch.uint8
    assert 0<=idx.min() and idx.max()<288*n and bool(((idx%n>0)&(idx%n<n-128)).all())
    return kv,obj,got,meta


def compare(orig,base,got,extra):
    idx,scale,packed = (x.cuda() for x in extra)
    n = orig[0][0].size(2)
    for l,(baseline,actual) in enumerate(zip(base,got)):
        mask = idx//(8*n)==l
        h,t = idx[mask].long()//n%8,idx[mask].long()%n
        for j,(src,x) in enumerate(zip(baseline,actual)):
            diff = orig[l][j][0,h,t].float()-src[0,h,t].float()
            amplitude = diff.abs().mean(1).half()
            assert torch.equal(amplitude,scale[mask,j])
            raw = packed[mask,j].int()
            signs = torch.stack([(raw//(2**k))%2 for k in range(8)],-1).flatten(1)
            assert torch.equal(signs,diff>=0)
            value = amplitude.float()[:,None]
            expected = src.clone()
            expected[0,h,t] = (src[0,h,t].float()+torch.where(diff>=0,value,-value)).bfloat16()
            assert torch.equal(expected,x)


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    digest()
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
    data = clean_data(tok,2840,COUNT,943)+facts.examples(tok,COUNT,944)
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
        for name,actual,wire in (("coded",base,transmit(obj[0])[1]),("patch",got,meta["wire"])):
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
        return sum(v["patch"][key]-v["coded"][key] for v in report.values())
    peak,worst = max(r["peak"] for r in records),max(r["elapsed"] for r in records)
    passed = (diff("kl")<0 and diff("spans")>=0 and report["facts"]["patch"]["spans"]>=report["facts"]["coded"]["spans"]
              and peak<=29 and worst<60 and all(v["patch"]["ratio"]>200 for v in report.values()))
    summary = dict(hashes=hashes,report=report,corpus=hashlib.sha256(str(data).encode()).hexdigest(),
                   records=records,peak=peak,worst=worst,gpu=torch.cuda.get_device_name(),
                   seconds=time.monotonic()-start,passed=passed)
    (OUT/"fit.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
