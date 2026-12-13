"""Cross-fit readout compensation against disjoint attention queries and future teacher outputs."""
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
from notes.p72 import ordinal as prompts
from notes.p82.replay import ROOT,complete,files
from notes.p75 import facts
from notes.p77.transfer import PACK as BASE
from notes.p82.fit import build as parent
from notes.p82.replay import PACK,NEW,FIXED,digest

DEST = Path("corrected")
COUNT = 6


def build(high=False):
    code = parent()
    assert hashlib.sha256(code).hexdigest()==NEW
    code = code.replace(b"class KVCompressor(Predictive):",b"class Readout(Predictive):")+Path("notes/p102/fusion.py.in").read_bytes()
    if high:
        code = code.replace(b"593 - 171000/n",b"326 - 171000/n").replace(b"n*727-used",b"n*486-used")
    return code


def stage(high):
    code = build(high)
    compile(code,"compress.py","exec")
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    shutil.copyfile(PACK/"assets.pt",DEST/"assets.pt")
    asset = (DEST/"assets.pt").read_bytes()
    assert hashlib.sha256(asset).hexdigest()==FIXED and len(asset)<100<<20 and len(code)<1<<20
    return dict(code=hashlib.sha256(code).hexdigest(),code_bytes=len(code),assets=FIXED,asset_bytes=len(asset))


def check(obj,base,prior,actual,kv,hold):
    idx,qa,sa,qb,sb = obj[1]
    assert idx.dtype==torch.int16 and (idx[1:]>idx[:-1]).all()
    assert 0<=idx.min() and idx.max()<288*12
    assert qa.shape==qb.shape==(len(idx),128) and qa.dtype==qb.dtype==torch.int8
    assert sa.shape==sb.shape==(len(idx),1) and sa.dtype==sb.dtype==torch.float16
    def matrix(q,s):
        m = torch.zeros((288,12,128))
        m[idx.long()//12,idx.long()%12] = q.float()*s.float()
        return m.cuda()
    a = matrix(qa,sa).transpose(1,2)
    b = matrix(qb,sb)
    r = len(idx)
    error = torch.zeros(2,device="cuda")
    for l,((k,v),(k1,v1),raw,q) in enumerate(zip(base,actual,kv,hold)):
        assert torch.equal(k,k1) and torch.equal(v[:,:,0],v1[:,:,0])
        old = v[0,:,1:].float()
        expected = (old+(old @ a[8*l:8*l+8]) @ b[8*l:8*l+8]).bfloat16()
        assert torch.equal(v1[0,:,1:],expected) and torch.isfinite(expected).all()
        # The preceding 32 queries are excluded from the fit. Replace all V in one read.
        def output(pair):
            keys,values = [t[0,:,:N-320].float() for t in pair]
            z = q[0].reshape(8,-1,128).float() @ keys.transpose(1,2)
            return (z/128**.5).softmax(-1) @ values
        ref = output(raw)
        for j,pair in enumerate((prior[l],(k1,v1))):
            error[j] += (output(pair)-ref).square().mean()
    return r,(error/36).tolist()


@torch.no_grad()
def main():
    tick = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    digest()
    high = sys.argv[-1]=='rate'
    hashes = stage(high)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    enc,dec = get_codecs(DEST,model,tok)
    refdir = PACK
    if high:
        refdir = ROOT/"p82-rate/kvhack/corrected"
        complete(refdir.parents[1]/"out")
        files(refdir,"710db9f1eb34afd899dde3d4920514709ea8e1d51bf34cd900487a5dff472832",FIXED)
    prev,previous = get_codecs(refdir,model,tok)
    old = harness.load_solution(str(BASE/"compress.py"),None,None)
    data = prompts.records(tok,COUNT,1021)+facts.examples(tok,COUNT,1022)
    assert len({tuple(d[1]) for d in data})==len(data)==COUNT*3
    report = {}
    for kind,seq,tags in data:
        harness.ST.update(mode="prefill",W=288,queries={},masks={})
        kv = prefill(model,seq)
        queries = [harness.ST["queries"][i] for i in range(36)]
        assert all(q.shape==(1,32,288,128) for q in queries)
        torch.cuda.synchronize()
        t = time.monotonic()
        obj,wire = transmit(enc.compress(kv,[q[:,:,-256:] for q in queries],dict(context_length=N)))
        got = dec.decompress(obj)
        torch.cuda.synchronize()
        elapsed = time.monotonic()-t
        base = old.decompress(obj[0])
        ref,cost0 = transmit(prev.compress(kv,[q[:,:,-128:] for q in queries],dict(context_length=N)))
        prior = previous.decompress(ref)
        assert torch.equal(old.symbols(ref[0][0]),old.symbols(obj[0][0]))
        assert all(torch.equal(x,y) for x,y in zip(ref[0][1],obj[0][1]))
        r,errors = check(obj,base,prior,got,kv,[q[:,:,:32] for q in queries])
        src = facts if kind=="facts" else prompts
        req = src.request(tok,tags)
        teacher = score(model,kv,req)
        ok = (teacher.argmax(-1)==req[-1]).view(src.Q,src.T)
        row = report.setdefault(kind,dict(full=0,components=[],worst=0.))
        row["full"] += int(ok.all(1).sum())
        row["worst"] = max(row["worst"],elapsed)
        row["components"].append(r)
        for i,(name,cache,cost) in enumerate((("control",prior,cost0),("repair",got,wire))):
            lp = score(model,cache,req)
            kl = (teacher.exp()*(teacher-lp)).sum(-1)
            assert torch.isfinite(kl).all()
            same = ok & (lp.argmax(-1)==req[-1]).view(src.Q,src.T)
            arm = row.setdefault(name,dict(kl=0.,spans=0,tokens=0,mse=0.,wire=0))
            arm["kl"] += float(kl.mean())/COUNT
            arm["mse"] += errors[i]/COUNT
            arm["wire"] += cost
            arm["ratio"] = 147456*N*COUNT/arm["wire"]
            arm["spans"] += int(same.all(1).sum())
            arm["tokens"] += int(same.sum())
        del kv,got,base,prior,ref,queries,teacher,lp,cache,obj
        harness.check_hooks(model)
        print(kind,r,errors,row["repair"]["spans"],flush=True)
    assert versions==[p._version for p in model.parameters()]
    def delta(k):
        return sum(v["repair"][k]-v["control"][k] for v in report.values())
    passed = (delta("mse")<0 and delta("kl")<=0 and delta("spans")>=0
              and report["facts"]["repair"]["spans"]>=report["facts"]["control"]["spans"]
              and all(v["repair"]["ratio"]>(300 if high else 200) for v in report.values()))
    meta = dict(high=high,hashes=hashes,report=report,corpus=hashlib.sha256(str(data).encode()).hexdigest(),
                passed=passed,seconds=time.monotonic()-tick,peak=torch.cuda.max_memory_allocated()/2**30,
                gpu=torch.cuda.get_device_name())
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(report,passed,flush=True)


if __name__=="__main__":
    main()

