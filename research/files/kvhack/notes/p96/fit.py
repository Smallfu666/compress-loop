"""Vary the rate by self-checking teacher confidence. Always charge the selected packet."""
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
    for x,y in (
        (b"class KVCompressor(Predictive):",b"class Readout(Predictive):"),
        (b"def quantized(self, codes, n):",b"def quantized(self, codes, n, primary):"),
        (b"593 - 171000/n",b"primary - 171000/n"),
        (b"self.quantized(self.analyze(kv), n)",b"self.quantized(self.analyze(kv), n, info['primary'])"),
        (b"def quantized(self,codes,n):",b"def quantized(self,codes,n,primary):"),
        (b"super().quantized(codes,n)",b"super().quantized(codes,n,primary)"),
        (b"def rank(base):",b"def rank(base,limit):"),
        (b"header[0]*727",b"header[0]*limit"),
        (b"self.rank(base)",b"self.rank(base,info['limit'])"),
    ):
        assert code.count(x)==1,x
        code = code.replace(x,y)
    return code+b"\n\n"+Path("notes/p96/confidence.py.in").read_bytes()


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
    assert obj[0] in (0,1)
    return kv,obj,got,meta,queries,info


@torch.no_grad()
def main():
    tick = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    digest()
    hashes = stage()
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    state = [(w._version,w.requires_grad) for w in model.parameters()]
    pair = get_codecs(DEST,model,tok)
    orig,dec = get_codecs(SRC,model,tok)
    records = []
    for n in (4096,16384):
        seq = wikitext_segments(tok,7,n)[-1]
        kv,obj,got,meta,queries,info = trial(model,pair,seq)
        records.append(meta)
        del kv,obj,got,queries,info
        harness.check_hooks(model)
    data = clean_data(tok,2910,COUNT,961)+facts.examples(tok,COUNT,962)
    assert len({tuple(d[1]) for d in data})==3*COUNT
    report = {}
    chosen = []
    for kind,seq,tags in data:
        kv,obj,got,meta,queries,info = trial(model,pair,seq)
        records.append(meta)
        chosen.append(obj[0])
        independent = dec.decompress(obj[1])
        assert all(torch.equal(a,b) for p,q in zip(got,independent) for a,b in zip(p,q))
        del independent
        fixed,cost = transmit(orig.compress(kv,queries,info))
        base = dec.decompress(fixed)
        source = facts if kind=="facts" else prompts
        req = source.request(tok,tags)
        teacher = score(model,kv,req)
        valid = (teacher.argmax(-1)==req[-1]).view(-1,source.T)
        row = report.setdefault(kind,dict(full=0,rates=[0,0]))
        row["full"] += int(valid.all(1).sum())
        row["rates"][obj[0]] += 1
        for name,actual,wire in (("coded",base,cost),("adaptive",got,meta["wire"])):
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
        del kv,teacher,lp,actual,base,got,obj,queries,info,fixed
        print(kind,row["rates"],row["adaptive"]["spans"],flush=True)
        harness.check_hooks(model)
        assert [(w._version,w.requires_grad) for w in model.parameters()]==state
    def diff(key):
        return sum(v["adaptive"][key]-v["coded"][key] for v in report.values())
    peak,worst = max(r["peak"] for r in records),max(r["elapsed"] for r in records)
    ratio = N*147456*len(data)/sum(v["adaptive"]["wire"] for v in report.values())
    passed = (set(chosen)=={0,1} and ratio>200 and (diff("kl")<0 or diff("spans")>0) and diff("spans")>=0
              and report["facts"]["adaptive"]["spans"]>=report["facts"]["coded"]["spans"]
              and peak<=29 and worst<60)
    summary = dict(hashes=hashes,report=report,corpus=hashlib.sha256(str(data).encode()).hexdigest(),
                   records=records,ratio=ratio,peak=peak,worst=worst,gpu=torch.cuda.get_device_name(),
                   seconds=time.monotonic()-tick,passed=passed)
    (OUT/"fit.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
