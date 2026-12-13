"""Prefix-only rounding changes with an equal-flip random control and unchanged cold decoder."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import OUT,N,REV,harness,score
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p61 import prompts
from notes.p61.clean import clean_data
from notes.p75 import facts
from notes.p82.fit import build as allocator
from notes.p97.fit import SRC,CODE,FIXED,complete,files
from notes.p100.decision import choose
from tools.sens import wikitext_segments

DEST = Path("corrected")
COUNT = 6


def build():
    base = allocator().replace(b"593 - 171000/n",b"326 - 171000/n").replace(b"header[0]*727",b"header[0]*486")
    assert hashlib.sha256(base).hexdigest()==CODE and base==(SRC/"compress.py").read_bytes()
    point = b"q, step = self.quantized(self.analyze(kv), n)"
    assert base.count(point)==1
    code = base.replace(point,b"q, step = self.direction(kv,queries,n)")
    return (code+b"\n"+Path("notes/p100/direction.py.in").read_bytes()+b"\n\n"
            +Path("notes/p100/decision.py").read_bytes())


def stage():
    complete(SRC.parents[1]/"out")
    files(SRC,CODE,FIXED)
    code = build()
    compile(code,"compress.py","exec")
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    shutil.copyfile(SRC/"assets.pt",DEST/"assets.pt")
    return files(DEST,hashlib.sha256(code).hexdigest(),FIXED)


def test_moves():
    torch.manual_seed(1000)
    for n in (1,17,513):
        a = torch.randn(512,n,device="cuda").T
        a[0,:6] = a.new_tensor([2.5,-2.5,1.5,-1.5,.5,-.5])
        for g in (torch.rand_like(a)-.5,torch.zeros_like(a)):
            original = a.clone()
            state = torch.cuda.get_rng_state()
            new = choose(a,g)
            rnd = choose(a,g,True)
            assert torch.equal(torch.cuda.get_rng_state(),state) and torch.equal(a,original)
            nearest = a.round()
            allowed = (nearest-a).abs()>=.4
            other = torch.where(a>nearest,a.ceil(),a.floor())
            gain = (nearest-other)*g
            top = gain[allowed & (gain>0)].sort(descending=True).values[:a.numel()//100]
            for x in (new,rnd):
                changed = x!=nearest
                assert not (changed & ~allowed).any() and torch.equal(x[changed],other[changed])
                assert int(changed.sum())==len(top)
            assert torch.allclose(((nearest-new)*g).sum(),top.sum(),atol=1e-5)
            assert torch.equal(rnd,choose(a,g,True))


def compare(q0,q1,q2):
    for i in (0,1536):
        assert torch.equal(q0[i:i+1024],q1[i:i+1024]) and torch.equal(q0[i:i+1024],q2[i:i+1024])
        a,b,c = (q[i+1024:i+1536] for q in (q0,q1,q2))
        assert (b-a).abs().max()<=1 and (c-a).abs().max()<=1
        assert int((b!=a).sum())==int((c!=a).sum()) and 0<int((c!=a).sum())<=a.numel()//100


@torch.no_grad()
def main():
    tick = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    test_moves()
    hashes = stage()
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    orig,cold = get_codecs(SRC,model,tok)
    enc,dec = get_codecs(DEST,model,tok)
    random,_ = get_codecs(DEST,model,tok)
    random.randomized = True
    data = clean_data(tok,3130,COUNT,1001)+facts.examples(tok,COUNT,1002)
    cases = [("shape",wikitext_segments(tok,5,n)[-1],None) for n in (4096,16384)]
    assert len({tuple(d[1]) for d in data})==len(data)==COUNT*3
    records,report = [],{}
    for kind,seq,tags in cases+data:
        n = len(seq)
        harness.ST.update(mode="prefill",W=128,queries={},masks={})
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        kv = prefill(model,seq)
        queries = [harness.ST["queries"][i] for i in range(36)]
        info = dict(input_ids=torch.tensor([seq],device="cuda"),context_length=n,query_window=128)
        obj,cost = transmit(enc.compress(kv,queries,info))
        got = dec.decompress(obj)
        torch.cuda.synchronize()
        elapsed = time.monotonic()-start
        peak = torch.cuda.max_memory_allocated()/2**30
        records.append(dict(n=n,wire=cost,ratio=n*147456/cost,elapsed=elapsed,peak=peak))
        twin = cold.decompress(obj)
        assert len(got)==36 and all(torch.equal(a,b) and a.isfinite().all() and a.shape==(1,8,n,128)
                                     for p,q in zip(got,twin) for a,b in zip(p,q))
        del twin
        if tags is None:
            print(records[-1],flush=True)
            del kv,queries,obj,got
            continue
        src = facts if kind=="facts" else prompts
        req = src.request(tok,tags)
        teacher = score(model,kv,req)
        ok = (teacher.argmax(-1)==req[-1]).view(src.Q,src.T)
        row = report.setdefault(kind,dict(full=0))
        row["full"] += int(ok.all(1).sum())
        saved = []
        for name,codec in (("chosen",enc),("base",orig),("random",random)):
            if codec is enc:
                archive,cache,size = obj,got,cost
            else:
                archive,size = transmit(codec.compress(kv,queries,info))
                cache = cold.decompress(archive)
            assert archive[0][0][1]==obj[0][0][1]
            saved.append(cold.symbols(archive[0][0]))
            lp = score(model,cache,req)
            hits = (lp.argmax(-1)==req[-1]).view_as(ok) & ok
            m = row.setdefault(name,dict(kl=0.,spans=0,tokens=0,wire=0))
            m["kl"] += float((teacher.exp()*(teacher-lp)).sum(-1).mean())/COUNT
            m["spans"] += int(hits.all(1).sum())
            m["tokens"] += int(hits.sum())
            m["wire"] += size
            m["ratio"] = N*147456*COUNT/m["wire"]
            del cache,archive
        compare(saved[1],saved[0],saved[2])
        print(kind,row["chosen"]["spans"],row["base"]["spans"],flush=True)
        del saved,kv,queries,got,obj
        harness.check_hooks(model)
    assert versions==[p._version for p in model.parameters()]
    def total(arm,key):
        return sum(v[arm][key] for v in report.values())
    def gain(name):
        return 1-total(name,"kl")/total("base","kl")
    peak = max(v["peak"] for v in records)
    worst = max(v["elapsed"] for v in records)
    passed = (gain("chosen")>=.10 and gain("chosen")>=2*gain("random")
              and all(r["chosen"]["ratio"]>300 for r in report.values()) and peak<=29 and worst<60
              and total("chosen","spans")>=total("base","spans")
              and report["facts"]["chosen"]["spans"]>=report["facts"]["base"]["spans"])
    result = dict(hashes=hashes,records=records,report=report,gain=gain("chosen"),random_gain=gain("random"),
                  passed=passed,corpus=hashlib.sha256(str(data).encode()).hexdigest(),
                  peak=peak,worst=worst,seconds=time.monotonic()-tick,gpu=torch.cuda.get_device_name())
    (OUT/"fit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("pass",passed,flush=True)


if __name__=="__main__":
    main()
