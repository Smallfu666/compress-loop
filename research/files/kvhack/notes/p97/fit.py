"""Joint dequantization in the received primary coordinates. No side information at inference."""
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
from notes.p77.filter import predict
from notes.p82.fit import build as allocator
from notes.p82.replay import ROOT,files,FIXED,complete
from notes.p97.restore import posterior
from tools.sens import wikitext_segments

SRC = ROOT/"p82-rate/kvhack/corrected"
CODE = "710db9f1eb34afd899dde3d4920514709ea8e1d51bf34cd900487a5dff472832"
DEST = Path("corrected")
COUNT = 6


def build():
    base = allocator().replace(b"593 - 171000/n",b"326 - 171000/n").replace(b"header[0]*727",b"header[0]*486")
    assert hashlib.sha256(base).hexdigest()==CODE and base==(SRC/"compress.py").read_bytes()
    replace = b"coeff = self.symbols(archive).T.float() * step"
    attach = b'self.blocks = []'
    assert base.count(replace)==base.count(attach)==1
    return (base.replace(replace,b"coeff = posterior(self.symbols(archive).T.float(),self.posterior) * step")
            .replace(attach,attach+b'\n        self.posterior = tuple(x.float() for x in raw[0]["posterior"])')
            +b"\n\n"+Path("notes/p97/restore.py").read_bytes())


def stage(params):
    code = build()
    compile(code,"compress.py","exec")
    raw = torch.load(SRC/"assets.pt",map_location="cpu",weights_only=True)
    raw[0]["posterior"] = tuple(x.detach().half().cpu() for x in params)
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    torch.save(raw,DEST/"assets.pt")
    data = (DEST/"assets.pt").read_bytes()
    assert len(data)<=100<<20 and len(code)<=1<<20
    return files(DEST,hashlib.sha256(code).hexdigest(),hashlib.sha256(data).hexdigest())


def target(codes,step):
    return torch.cat([part for k,v,cross in codes for part in (k,v-k@cross)],1)/step


@torch.no_grad()
def corpus(model,enc,data):
    batches = []
    for i,(_,seq,_) in enumerate(data):
        harness.ST.update(mode="prefill",W=128,queries={},masks={})
        kv = prefill(model,seq)
        codes = enc.analyze(kv)
        q,step = enc.quantized(codes,N)
        # Undo the transfer-only predictor directly, bypassing rANS during training.
        q[:1536].add_(predict(q,enc.integer))
        batches.append((q.T.contiguous().short(),target(codes,step).half()))
        del kv,codes,q
        if i%6==5:
            print("train set",i+1,flush=True)
    return batches


@torch.enable_grad()
def train(samples):
    torch.manual_seed(9701)
    def zero(*shape):
        return torch.zeros(*shape,device="cuda")
    def matrix(n,m):
        return torch.randn(n,m,device="cuda")*(.35/n**.5)
    rms,err,count = (zero(3072) for _ in range(3))
    for q,y in samples:
        x = q.float()
        rms += x.square().sum(0)
        err += ((y.float()-x)*x.sign()).sum(0)
        count += (q!=0).sum(0)
    norm = (rms/(len(samples)*(N-1))).clamp_min(.16).rsqrt()
    params = [norm,(err/count.clamp_min(32)).clamp(-.3,.3),matrix(3072,896),zero(896,3072),
              matrix(3072,128),matrix(3072,128),zero(896),zero(3072)]
    weights = [x.requires_grad_() for x in params[1:]]
    optim = torch.optim.AdamW(weights,lr=.0017,weight_decay=.03)
    for epoch in range(9):
        if epoch in (6,8):
            optim.param_groups[0]["lr"] *= .35
        stat = zero(2)
        for idx in torch.randperm(len(samples)).tolist():
            q,target = samples[idx]
            x,y = q.float(),target.float()
            optim.zero_grad(set_to_none=True)
            estimate = posterior(x,params)
            mse = (estimate-y).square().mean()
            assert mse.isfinite()
            mse.backward()
            optim.step()
            stat[0] += (x-y).square().mean()
            stat[1] += mse.detach()
        print("epoch",epoch,(stat/len(samples)).tolist(),flush=True)
    return [x.detach() for x in params]


@torch.no_grad()
def main():
    tick = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    complete(SRC.parents[1]/"out")
    files(SRC,CODE,FIXED)
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    orig,dec = get_codecs(SRC,model,tok)
    state = [(x._version,x.requires_grad) for x in model.parameters()]
    training = clean_data(tok,3000,12,971)+facts.examples(tok,12,972)
    data = clean_data(tok,3060,COUNT,973)+facts.examples(tok,COUNT,974)
    assert len({tuple(d[1]) for d in training+data})==len(training)+len(data)
    params = train(corpus(model,orig,training))
    hashes = stage(params)
    del params
    enc,cold = get_codecs(DEST,model,tok)
    report = {}
    records = []
    cases = [("shape",wikitext_segments(tok,7,n)[-1],None) for n in (4096,16384)]
    for kind,seq,tags in cases+data:
        n = len(seq)
        harness.ST.update(mode="prefill",W=128,queries={},masks={})
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t = time.monotonic()
        kv = prefill(model,seq)
        queries = [harness.ST["queries"][i] for i in range(36)]
        info = dict(input_ids=torch.tensor([seq],device="cuda"),context_length=n,query_window=128)
        obj,wire = transmit(enc.compress(kv,queries,info))
        got = cold.decompress(obj)
        torch.cuda.synchronize()
        dt = time.monotonic()-t
        peak = torch.cuda.max_memory_allocated()/2**30
        records.append(dict(n=n,wire=wire,ratio=147456*n/wire,peak=peak,elapsed=dt))
        assert len(got)==36 and all(t.shape==(1,8,n,128) and t.dtype==torch.bfloat16 and t.isfinite().all()
                                    for pair in got for t in pair)
        if tags is None:
            twin = enc.decompress(obj)
            assert all(torch.equal(a,b) for p,q in zip(got,twin) for a,b in zip(p,q))
            print(records[-1],flush=True)
            del got,kv,queries,twin,obj
            continue
        fixed,cost = transmit(orig.compress(kv,queries,info))
        base = dec.decompress(fixed)
        primary = obj[0][0]
        x = cold.symbols(primary).T.float()
        assert primary[1]==fixed[0][0][1] and torch.equal(x,orig.symbols(fixed[0][0]).T.float())
        target_latent = target(orig.analyze(kv),primary[1])
        z = posterior(x,cold.posterior)
        assert (z-x).abs().max()<=.441
        src = facts if kind=="facts" else prompts
        req = src.request(tok,tags)
        teacher = score(model,kv,req)
        ok = (teacher.argmax(-1)==req[-1]).view(src.Q,src.T)
        row = report.setdefault(kind,dict(full=0))
        row["full"] += int(ok.all(1).sum())
        for name,actual,units,size in (("old",base,x,cost),("new",got,z,wire)):
            lp = score(model,actual,req)
            kl = (teacher.exp()*(teacher-lp)).sum(-1)
            assert kl.isfinite().all()
            hits = (lp.argmax(-1)==req[-1]).view_as(ok) & ok
            m = row.setdefault(name,dict(spans=0,tokens=0,kl=0.,mse=0.,wire=0))
            m["spans"] += int(hits.all(1).sum())
            m["tokens"] += int(hits.sum())
            m["kl"] += float(kl.mean())/COUNT
            m["mse"] += float((units-target_latent).square().mean())/COUNT
            m["wire"] += size
            m["ratio"] = N*147456*COUNT/m["wire"]
        del actual,kv,teacher,lp,base,got,x,z,units,target_latent,fixed,obj,queries
        harness.check_hooks(model)
        assert [(w._version,w.requires_grad) for w in model.parameters()]==state
        print(kind,row["new"]["spans"],row["old"]["spans"],flush=True)
    def diff(key):
        return sum(r["new"][key]-r["old"][key] for r in report.values())
    peak = max(v["peak"] for v in records)
    worst = max(v["elapsed"] for v in records)
    passed = (all(r["new"]["ratio"]>300 for r in report.values()) and diff("mse")<0 and diff("kl")<0
              and diff("spans")>=0 and report["facts"]["new"]["spans"]>=report["facts"]["old"]["spans"]
              and peak<=29 and worst<60)
    meta = dict(hashes=hashes,report=report,corpus=hashlib.sha256(str(data).encode()).hexdigest(),
                train=hashlib.sha256(str(training).encode()).hexdigest(),records=records,peak=peak,worst=worst,
                passed=passed,seconds=time.monotonic()-tick,gpu=torch.cuda.get_device_name())
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("pass",passed,flush=True)


if __name__=="__main__":
    main()
