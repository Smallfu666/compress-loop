"""Optimistic block-mean measurement. No payload from this probe is a contest entry."""
import hashlib
import json
from pathlib import Path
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
from notes.p97.fit import SRC,CODE,FIXED,complete,files

COUNT = 6


def fit_bias(encoder,codes,archive):
    q = encoder.symbols(archive).T.float()
    step = archive[1]
    n = q.size(0)
    delta = torch.zeros_like(q)
    energy = torch.zeros(2,device=q.device)
    for b,(_,value,cross) in enumerate(codes):
        i = b*1536
        received = q[:,i:i+1024]*step
        error = value-received@cross-q[:,i+1024:i+1536]*step
        length = (-n)%64
        padded = torch.cat((error,error.new_zeros((length,512))))
        mean = padded.view(-1,64,512).mean(1)
        if length:
            mean[-1] *= 64/(64-length)
        dc = mean.repeat_interleave(64,dim=0)[:n]
        # Orthogonal projection onto vectors constant within each non-overlapping block.
        assert torch.isclose((dc*error).sum(),dc.square().sum(),rtol=2e-5,atol=.01)
        delta[:,i+1024:i+1536] = dc/step
        energy[0] += dc.square().sum()
        energy[1] += error.square().sum()
    return delta,energy


def read_error(raw,est,hold):
    error = torch.zeros((),device="cuda")
    for ref,approx,q in zip(raw,est,hold):
        def read(pair):
            k,v = (x[0,:,:N-256].float() for x in pair)
            z = q[0].reshape(8,-1,128).float() @ k.transpose(1,2)
            return (z/128**.5).softmax(-1) @ v
        error += (read(ref)-read(approx)).square().mean()
    return float(error/36)


@torch.no_grad()
def main():
    tick = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    complete(SRC.parents[1]/"out")
    hashes = files(SRC,CODE,FIXED)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    enc,dec = get_codecs(SRC,model,tok)
    class Oracle(type(enc)):
        def symbols(self,archive):
            return super().symbols(archive).float()+self.delta.T
    patched = Oracle(None,None)
    data = clean_data(tok,3100,COUNT,991)+facts.examples(tok,COUNT,992)
    assert len({tuple(d[1]) for d in data})==len(data)==COUNT*3
    report = {}
    worst = 0.
    for kind,seq,tags in data:
        start = time.monotonic()
        harness.ST.update(mode="prefill",W=160,queries={},masks={})
        kv = prefill(model,seq)
        queries = [harness.ST["queries"][i] for i in range(36)]
        q = [x[:,:,-128:] for x in queries]
        hold = [x[:,:,:32] for x in queries]
        info = dict(input_ids=torch.tensor([seq],device="cuda"),context_length=N)
        obj,cost = transmit(enc.compress(kv,q,info))
        base = dec.decompress(obj)
        patched.delta,energy = fit_bias(enc,enc.analyze(kv),obj[0][0])
        oracle = patched.compress(kv,q,info)
        shifted = patched.decompress(oracle)
        assert torch.equal(enc.symbols(obj[0][0]),enc.symbols(oracle[0][0]))
        src = facts if kind=="facts" else prompts
        req = src.request(tok,tags)
        teacher = score(model,kv,req)
        ok = (teacher.argmax(-1)==req[-1]).view(src.Q,src.T)
        row = report.setdefault(kind,dict(full=0,dc=0.,energy=0.,wire=0))
        row["full"] += int(ok.all(1).sum())
        row["wire"] += cost
        row["dc"] += float(energy[0])
        row["energy"] += float(energy[1])
        for name,cache in (("base",base),("oracle",shifted)):
            lp = score(model,cache,req)
            hits = (lp.argmax(-1)==req[-1]).view_as(ok) & ok
            m = row.setdefault(name,dict(kl=0.,read=0.,spans=0,tokens=0))
            m["kl"] += float((teacher.exp()*(teacher-lp)).sum(-1).mean())/COUNT
            m["read"] += read_error(kv,cache,hold)/COUNT
            m["spans"] += int(hits.all(1).sum())
            m["tokens"] += int(hits.sum())
        worst = max(worst,time.monotonic()-start)
        print(kind,row["dc"]/row["energy"],row["oracle"]["spans"],flush=True)
        del kv,obj,base,oracle,shifted,cache,patched.delta,queries,hold,q
        harness.check_hooks(model)
    assert versions==[p._version for p in model.parameters()]
    def total(arm,key):
        return sum(v[arm][key] for v in report.values())
    ratio = len(data)*N*147456/sum(v["wire"] for v in report.values())
    fraction = sum(v["dc"] for v in report.values())/sum(v["energy"] for v in report.values())
    gain = 1-total("oracle","read")/total("base","read")
    passed = fraction>=3/64 and gain>=.20 and total("oracle","spans")>=total("base","spans")
    result = dict(control=hashes,base_ratio=ratio,oracle_ratio=None,report=report,fraction=fraction,gain=gain,
                  worst=worst,passed=passed,corpus=hashlib.sha256(str(data).encode()).hexdigest(),
                  peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-tick,
                  gpu=torch.cuda.get_device_name())
    (OUT/"fit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("pass",passed,flush=True)


if __name__=="__main__":
    main()
