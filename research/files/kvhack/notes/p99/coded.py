"""Check actual block coding on 18 independent prefixes, counting every copy on the wire."""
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
from notes.p99.fit import fit_bias
from tools.sens import wikitext_segments

DEST = Path("corrected")
COUNT = 6


def build():
    code = allocator().replace(b"593 - 171000/n",b"326 - 171000/n").replace(b"header[0]*727",b"header[0]*486")
    assert hashlib.sha256(code).hexdigest()==CODE and code==(SRC/"compress.py").read_bytes()
    for old,new in (
        (b"q, step = self.quantized(self.analyze(kv), n)",b"codes = self.analyze(kv)\n        q, step = self.quantized(codes,n)\n        dc = self.make_offsets(codes,q,step)\n        del codes"),
        (b"v.cpu() if torch.is_tensor(v) else v for k,v in stream.items()}", b"v.cpu() if torch.is_tensor(v) else v for k,v in stream.items()}, dc"),
        (b"n, step, sink, _ = archive",b"n, step, sink, _, _ = archive"),
        (b"coeff = self.symbols(archive).T.float() * step",b"coeff = self.restore(archive) * step"),
        (b"payload = [header[2],*side]",b"payload = [header[2],*header[4],*side]"),
    ):
        assert code.count(old)==1,old
        code = code.replace(old,new)
    return code+b"\n"+Path("notes/p99/block.py.in").read_bytes()


def stage():
    complete(SRC.parents[1]/"out")
    files(SRC,CODE,FIXED)
    code = build()
    compile(code,"compress.py","exec")
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    shutil.copyfile(SRC/"assets.pt",DEST/"assets.pt")
    return files(DEST,hashlib.sha256(code).hexdigest(),FIXED)


def check(encoder,kv,archive):
    q = encoder.symbols(archive[:4]).T.float()
    expected,_ = fit_bias(encoder,encoder.analyze(kv),archive[:4])
    packed,scales = archive[4]
    assert packed.dtype==torch.uint8 and scales.dtype==torch.float16
    assert packed.shape==((len(q)+63)//64,512) and scales.shape==(len(packed),1)
    tol = scales.cuda().float().repeat_interleave(64,0)[:len(q)]
    full = encoder.restore(archive)
    assert ((full-q-expected).abs()<=tol*.503+2e-5).all()
    for i in (0,1536):
        assert torch.equal(full[:,i:i+1024],q[:,i:i+1024])


@torch.no_grad()
def main():
    tick = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    hashes = stage()
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    orig,cold = get_codecs(SRC,model,tok)
    enc,dec = get_codecs(DEST,model,tok)
    data = clean_data(tok,3170,COUNT,993)+facts.examples(tok,COUNT,994)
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
        check(dec,kv,obj[0][0])
        twin = enc.decompress(obj)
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
        old,wire = transmit(orig.compress(kv,queries,info))
        assert torch.equal(cold.symbols(old[0][0]),dec.symbols(obj[0][0][:4]))
        for name,cache,size in (("coded",got,cost),("base",cold.decompress(old),wire)):
            lp = score(model,cache,req)
            hits = (lp.argmax(-1)==req[-1]).view_as(ok) & ok
            m = row.setdefault(name,dict(kl=0.,spans=0,tokens=0,wire=0))
            m["kl"] += float((teacher.exp()*(teacher-lp)).sum(-1).mean())/COUNT
            m["spans"] += int(hits.all(1).sum())
            m["tokens"] += int(hits.sum())
            m["wire"] += size
            m["ratio"] = N*147456*COUNT/m["wire"]
        print(kind,row["coded"]["spans"],row["base"]["spans"],flush=True)
        del cache,old,kv,queries,got,obj
        harness.check_hooks(model)
    assert versions==[p._version for p in model.parameters()]
    def diff(key):
        return sum(v["coded"][key]-v["base"][key] for v in report.values())
    peak = max(v["peak"] for v in records)
    worst = max(v["elapsed"] for v in records)
    passed = (diff("kl")<0 and diff("spans")>0
              and all(r["coded"]["ratio"]>300 for r in report.values()) and peak<=29 and worst<60
              and report["facts"]["coded"]["spans"]>=report["facts"]["base"]["spans"])
    result = dict(hashes=hashes,records=records,report=report,passed=passed,
                  corpus=hashlib.sha256(str(data).encode()).hexdigest(),peak=peak,worst=worst,
                  seconds=time.monotonic()-tick,gpu=torch.cuda.get_device_name())
    (OUT/"coded.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("pass",passed,flush=True)


if __name__=="__main__":
    main()
