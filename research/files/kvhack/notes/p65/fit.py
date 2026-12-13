"""Fit a common-token source prior before quantization of both primary innovations."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import N, OUT, harness, score
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p60.basis import control,ASSET
from notes.p61.fit import SRC,CODE
from notes.p61.clean import clean_data
from notes.p61.prompts import T,Q,load,request

ROWS = 7168
CAL,HOLD = 32,8
DEST = Path("corrected")


def build():
    blob = control(352)
    assert (SRC/"compress.py").read_bytes()==blob and hashlib.sha256(blob).hexdigest()==CODE
    patches = [
        ("        self.blocks = []","""        self.blocks = []
        self.lookup, centers, width = raw[0]["prior"]
        self.centers = (centers.float() * width.float()).flatten(1)"""),
        ("352 - 171000/n","350 - 171000/n"),
        ("        q, step = self.quantized(self.analyze(kv), n)","""        idx = self.lookup[info["input_ids"].reshape(-1)[1:]]
        assert len(idx)==n-1
        prior = self.centers[idx.long()]
        residual = []
        for b,(k,v,cross) in enumerate(self.analyze(kv)):
            i = b*(RK+RV)
            pk = prior[:,i:i+RK]
            pv = prior[:,i+RK:i+RK+RV]
            residual.append((k-pk,v-pv-pk@cross,cross))
        q,step = self.quantized(residual,n)
        del residual,prior"""),
        ("for k,v in stream.items()}\n\n    def symbols","for k,v in stream.items()}, idx.cpu()\n\n    def symbols"),
        ("n, _, _, stream = archive","n, _, _, stream, _ = archive"),
        ("n, step, sink, _ = archive","n, step, sink, _, idx = archive"),
        ("coeff = self.symbols(archive).T.float() * step","coeff = self.symbols(archive).T.float() * step + self.centers[idx.cuda().long()]"),
    ]
    for old,new in patches:
        assert blob.count(old.encode())==1,old
        blob = blob.replace(old.encode(),new.encode())
    return blob


@torch.no_grad()
def train(model,tok,encoder,records):
    tokens = torch.tensor([seq[1:] for kind,seq,tags in records],device="cuda")
    freq = torch.bincount(tokens.flatten(),minlength=max(len(tok),155648))
    top = freq.topk(ROWS-1)
    keep = top.indices[top.values>=5]
    lookup = torch.zeros_like(freq,dtype=torch.int16)
    lookup[keep] = torch.arange(1,len(keep)+1,dtype=torch.int16,device="cuda")
    ids = lookup[tokens].long()
    count = torch.bincount(ids.flatten(),minlength=ROWS)
    table = torch.zeros(ROWS,3072,device="cuda")
    for i,(kind,seq,_) in enumerate(records):
        kv = prefill(model,seq)
        codes = encoder.analyze(kv)
        assert all(cross is not None for _,_,cross in codes)
        y = torch.cat([item for k,v,cross in codes for item in (k,v-k@cross)],1)
        table.index_add_(0,ids[i],y)
        del kv,codes,y
        if i%12==11:
            print("documents",i+1,flush=True)
    table.div_((count.float()+4.)[:,None])
    table[0].zero_()
    x = table.view(ROWS,-1,64)
    scale = (x.abs().amax(2,keepdim=True)/127).clamp_min(1e-6).half()
    q = (x/scale.float()).round().clamp(-127,127).to(torch.int8)
    print("learned",len(keep),"train coverage",float((ids>0).float().mean()),flush=True)
    return lookup.cpu(),q.cpu(),scale.cpu()


def stage(prior):
    code = build()
    raw = torch.load(SRC/"assets.pt",map_location="cpu",weights_only=True)
    raw[0]["prior"] = prior
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(code)
    torch.save(raw,DEST/"assets.pt")
    fixed = (DEST/"assets.pt").read_bytes()
    assert len(fixed)<=100<<20 and len(code)<=1<<20
    return dict(code=hashlib.sha256(code).hexdigest(),assets=hashlib.sha256(fixed).hexdigest(),
                code_bytes=len(code),asset_bytes=len(fixed))


@torch.no_grad()
def evaluate(model,tok,pairs,samples):
    out = {}
    for kind in ("text","symbols"):
        report = {k:dict(kl=0.,wire=0,tokens=0,spans=0,step=0.) for k in pairs}
        full = dict(tokens=0,spans=0)
        coverage = 0.
        for shard,seq,tags in samples:
            if shard!=kind:
                continue
            req = request(tok,tags)
            raw = prefill(model,seq)
            prior = score(model,raw,req)
            gold = prior.argmax(-1)
            valid = (gold==req[-1]).view(Q,T)
            def tally(m,correct):
                m["tokens"] += int(correct.sum())
                m["spans"] += int(correct.all(1).sum())
            tally(full,valid)
            for k,(enc,dec) in pairs.items():
                ids = torch.tensor([seq],device="cuda")
                obj,wire = transmit(enc.compress(raw,[],dict(input_ids=ids)))
                if k=="dual":
                    lookup = obj[0][-1]
                    assert lookup.dtype==torch.int16 and lookup.numel()==N-1
                    assert torch.equal(lookup,enc.lookup[ids[0,1:]].cpu())
                    coverage += float((lookup>0).float().mean())/HOLD
                decoded = dec.decompress(obj)
                lp = score(model,decoded,req)
                kl = (prior.exp()*(prior-lp)).sum(-1)
                assert torch.isfinite(kl).all()
                m = report[k]
                m["step"] += float(obj[0][1])/HOLD
                m["wire"] += wire
                m["kl"] += float(kl.mean())/HOLD
                tally(m,valid & (gold==lp.argmax(-1)).view(Q,T))
                del decoded,lp,obj
            del raw
        for m in report.values():
            m["ratio"] = N*147456*HOLD/m["wire"]
        out[kind] = dict(full=full,coverage=coverage,**report)
        print(kind,out[kind],flush=True)
    return out


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    assert hashlib.sha256((SRC/"assets.pt").read_bytes()).hexdigest()==ASSET
    compile(build(),"compress.py","exec")
    model,tok = load()
    versions = [p._version for p in model.parameters()]
    data = clean_data(tok,970,CAL+HOLD,651)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    base = get_codecs(SRC,model,tok)
    hashes = stage(train(model,tok,base[0],data[:2*CAL]))
    print("packed",hashes,corpus,flush=True)
    pairs = dict(control=base,dual=get_codecs(DEST,model,tok))
    report = evaluate(model,tok,pairs,data[2*CAL:])
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions and all(p.grad is None for p in model.parameters())
    def delta(k):
        return sum(v["dual"][k]-v["control"][k] for v in report.values())
    passed = (delta("kl")<0 and delta("spans")>=0 and delta("step")<0
              and all(v["dual"]["ratio"]>300 for v in report.values()))
    meta = dict(hashes=hashes,corpus=corpus,report=report,passed=passed,gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
