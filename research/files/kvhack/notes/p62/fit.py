"""Learn two compact tables for late residuals, with no model weights in the codebook."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import N, OUT, harness, score
from notes.p55.train import get_codecs,roundtrip
from notes.p56.fit import transmit
from notes.p58.fit import allocate,geometry
from notes.p60.basis import control,ASSET
from notes.p61.fit import SRC,CODE
from notes.p61.clean import clean_data
from notes.p61.prompts import T,Q,load,request
from solutions import v51

DEST = Path("corrected")
ROWS = 8192
HOLD = 7


def build():
    blob = control(352)
    assert (SRC/"compress.py").read_bytes()==blob and hashlib.sha256(blob).hexdigest()==CODE
    return blob.replace(b"class KVCompressor(Residual):",b"class Frozen(Residual):")+Path("notes/p62/extension.py.in").read_bytes()


def stage(mapping,table,side):
    raw = torch.load(SRC/"assets.pt",map_location="cpu",weights_only=True)
    raw[0]["lexical"] = (mapping.cpu(),table.cpu(),[(h,m,b) for h,m,a,b in side])
    blob = build()
    DEST.mkdir()
    (DEST/"compress.py").write_bytes(blob)
    torch.save(raw,DEST/"assets.pt")
    fixed = (DEST/"assets.pt").read_bytes()
    assert len(fixed)<=100<<20 and len(blob)<=1<<20
    return dict(code=hashlib.sha256(blob).hexdigest(),code_bytes=len(blob),
                assets=hashlib.sha256(fixed).hexdigest(),asset_bytes=len(fixed))


def directions(model,tok,pair,samples):
    gram = torch.zeros(576,128,128,device="cuda")
    stats = (torch.zeros(576,128,device="cuda"),gram,torch.zeros_like(gram))
    for i,(kind,seq,tags) in enumerate(samples):
        req = request(tok,tags)
        with torch.no_grad():
            raw = prefill(model,seq)
            teacher = score(model,raw,req)
            decoded,_ = roundtrip(pair,raw,seq)
        for pair_kv in decoded:
            for t in pair_kv:
                t.requires_grad_(True)
        lp = score(model,decoded,req)
        kl = (teacher.exp()*(teacher-lp)).sum(-1).view(Q,T)
        loss = .3*kl[:,:8].mean()+.7*kl[:,8:].mean()
        assert loss.isfinite()
        loss.backward()
        with torch.no_grad():
            geometry(zip(raw,decoded),*stats)
        if i%5==0:
            print("directions",i,kind,float(loss.detach()),flush=True)
        del raw,decoded,teacher,lp,loss,kl
    return allocate(stats,len(samples))


def targets(raw,decoded,axes):
    cos,sin = v51.rope_cos_sin(N,128,"cuda")
    pieces = []
    for idx,mu,analysis in axes:
        l,j,h = idx//16,(idx//8)%2,idx%8
        x = raw[l][j][0,h,1:].float()-decoded[l][j][0,h,1:].float()
        if j==0:
            x = v51.rope(x[:,None],cos[1:],sin[1:],inverse=True)[:,0]
        pieces.append((x-mu) @ analysis)
    return torch.cat(pieces,1)


@torch.no_grad()
def lexical(model,tok,pair,axes,samples):
    ids = torch.tensor([seq for _,seq,_ in samples],device="cuda")
    count = torch.bincount(ids.flatten(),minlength=max(len(tok),155648))
    mapping = torch.zeros_like(count,dtype=torch.int16)
    ordered = count.topk(ROWS-1)
    keep = ordered.indices[ordered.values>=3]
    mapping[keep] = torch.arange(1,len(keep)+1,dtype=torch.int16,device="cuda")
    indexed = mapping[ids].long()
    indices = (indexed[:,1:].reshape(-1),indexed[:,:-1].reshape(-1))
    y = torch.empty(len(samples),N-1,384,device="cuda")
    for i,(kind,seq,_) in enumerate(samples):
        raw = prefill(model,seq)
        decoded,_ = roundtrip(pair,raw,seq)
        y[i] = targets(raw,decoded,axes)
        del raw,decoded
        if i%8==7:
            print("table samples",i+1,flush=True)
    y = y.flatten(0,1)
    table = torch.zeros(2,ROWS,384,device="cuda")
    for _ in range(2):
        for j,idx in enumerate(indices):
            resid = y-table[1-j,indices[1-j]]
            table[j].zero_().index_add_(0,idx,resid)
            table[j] /= (torch.bincount(idx,minlength=ROWS).float()+16)[:,None]
            table[j,0].zero_()
            del resid
    assert torch.isfinite(table).all()
    print("learned rows",len(keep),flush=True)
    return mapping,table.half()


@torch.no_grad()
def test(model,tok,pair,candidate,axes,samples):
    out = {}
    for key in ("text","symbols"):
        results = {a:dict(kl=0.,tokens=0,spans=0,wire=0) for a in ("control","neutral","dual")}
        full = [0,0]
        sse,ref = 0.,0.
        for kind,seq,tags in samples:
            if kind!=key:
                continue
            req = request(tok,tags)
            raw = prefill(model,seq)
            teacher = score(model,raw,req)
            target = teacher.argmax(-1)
            gold = (target==req[-1]).view(Q,T)
            full[0] += int(gold.sum())
            full[1] += int(gold.all(1).sum())
            ids = torch.tensor([seq],device="cuda")
            obj,wire = transmit(candidate[0].compress(raw,[],dict(input_ids=ids)))
            base,old = transmit(obj[0])
            assert wire>old and obj[1].numel()==N and obj[1].dtype==torch.int16
            idx = obj[1].cuda().long()
            table = candidate[1].tables
            est = table[0,idx[1:]].float()+table[1,idx[:-1]].float()
            for name,dec,archive,nb in (("control",pair[1],base,old),
                ("neutral",candidate[1],(base,torch.zeros_like(obj[1])),wire),
                ("dual",candidate[1],obj,wire)):
                kv = dec.decompress(archive)
                if name=="control":
                    y = targets(raw,kv,axes)
                    ref += float(y.square().sum())
                    sse += float((y-est).square().sum())
                logits = score(model,kv,req)
                kl = (teacher.exp()*(teacher-logits)).sum(-1)
                assert torch.isfinite(kl).all()
                matched = (logits.argmax(-1)==target).view(Q,T) & gold
                r = results[name]
                r["wire"] += nb
                r["kl"] += float(kl.mean())/HOLD
                r["tokens"] += int(matched.sum())
                r["spans"] += int(matched.all(1).sum())
                del kv,logits
            del raw,teacher
        for r in results.values():
            r["ratio"] = 147456*N*HOLD/r["wire"]
        out[key] = dict(full=full,capture=1-sse/ref,**results)
        print(key,out[key],flush=True)
    return out


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    assert hashlib.sha256((SRC/"assets.pt").read_bytes()).hexdigest()==ASSET
    compile(build(),"compress.py","exec")
    model,tok = load()
    versions = [p._version for p in model.parameters()]
    records = [clean_data(tok,620,10,620),clean_data(tok,650,20,621),clean_data(tok,720,HOLD,622)]
    digest = hashlib.sha256(str(records).encode()).hexdigest()
    assert len({tuple(x[1]) for chunk in records for x in chunk})==2*(10+20+HOLD)
    pair = get_codecs(SRC,model,tok)
    side = directions(model,tok,pair,records[0])
    axes = [(i,m.cuda(),a.cuda()) for i,m,a,b in side]
    mapping,table = lexical(model,tok,pair,axes,records[1])
    hashes = stage(mapping,table,side)
    print("packed",digest,hashes,flush=True)
    report = test(model,tok,pair,get_codecs(DEST,model,tok),axes,records[2])
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions and all(p.grad is None for p in model.parameters())
    def diff(metric,a):
        return sum(r["dual"][metric]-r[a][metric] for r in report.values())
    passed = (all(r["dual"]["ratio"]>200 and r["capture"]>0 for r in report.values()) and
              all(diff("kl",a)<0 and diff("spans",a)>=0 for a in ("control","neutral")))
    meta = dict(hashes=hashes,corpus=digest,report=report,passed=passed,gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
