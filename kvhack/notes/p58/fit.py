"""Fitted dual projections for low-rate reconstruction in behavior-sensitive directions."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import REV, N, OUT, harness, score
from notes.p55.train import get_codecs, roundtrip
from notes.p56.audit import PACK, digest
from notes.p56.fit import build as original
from notes.p58.prompts import samples, requests, Q, T, FIT, HOLD
from solutions import v51

DEST = Path("corrected")


def build():
    base, side = original().split(b"class KVCompressor(Base):")
    _, pack = side.split(b"    @staticmethod\n    def pack(")
    methods = pack.split(b"    @torch.no_grad()")[0]
    init = side.split(b"    def __init__")[1].split(b"    def collect")[0]
    return (base+b"class Residual(Base):\n    def __init__"+init+
            b"    @staticmethod\n    def pack("+methods+Path("notes/p58/dual.py.in").read_bytes())


def stage(side):
    raw = torch.load(PACK/"assets.pt",weights_only=True,map_location="cpu")
    raw[0]["side"] = side
    DEST.mkdir()
    torch.save(raw,DEST/"assets.pt")
    code = build()
    (DEST/"compress.py").write_bytes(code)
    asset = (DEST/"assets.pt").read_bytes()
    assert len(code)<=1<<20 and len(asset)<=100<<20
    return dict(code=hashlib.sha256(code).hexdigest(),assets=hashlib.sha256(asset).hexdigest(),
                code_bytes=len(code),asset_bytes=len(asset))


def geometry(err, mu, gram, grad):
    basis = v51.rope_cos_sin(N,128,"cuda")
    contribution = torch.empty_like(grad)
    for l,(raw,approx) in enumerate(err):
        for j,(x,y) in enumerate(zip(raw,approx)):
            xi = (x[0,:,1:].float()-y[0,:,1:].float()).transpose(0,1)
            gi = y.grad[0,:,1:].float().transpose(0,1)
            if j==0:
                xi,gi = (v51.rope(v,basis[0][1:],basis[1][1:],inverse=True) for v in (xi,gi))
            k = slice(l*16+j*8,l*16+j*8+8)
            mu[k] += xi.mean(0)
            gram[k] += xi.permute(1,2,0) @ xi.transpose(0,1) / len(xi)
            contribution[k] = gi.permute(1,2,0) @ gi.transpose(0,1)
    norm = contribution.diagonal(dim1=-2,dim2=-1).sum()
    assert norm>0 and torch.isfinite(contribution).all()
    grad.add_(contribution/norm)


@torch.no_grad()
def allocate(stats, count):
    mu,e,g = (x/count for x in stats)
    cov = e - mu[:,:,None]*mu[:,None,:]
    d, u = torch.linalg.eigh(cov)
    # Shrink the small eigenvalues for a stable oblique projection.
    s = (d.clamp_min(0)+.01*d.mean(1,keepdim=True).clamp_min(1e-10)).sqrt()
    a = u*s[:,None,:]
    inv = u/s[:,None,:]
    weighted = a.transpose(1,2) @ g @ a
    impact, v = torch.linalg.eigh(weighted)
    assert torch.isfinite(impact).all()
    winners = impact.flatten().topk(384).indices // 128
    rank = torch.bincount(winners,minlength=576)
    side = []
    for h,r in enumerate(rank.tolist()):
        if r==0:
            continue
        vec = v[h,:,-r:]
        analysis = inv[h] @ vec
        synthesis = (a[h] @ vec).T
        assert float((synthesis @ analysis - torch.eye(r,device="cuda")).abs().max())<.002
        side.append((h,mu[h].cpu(),analysis.cpu(),synthesis.contiguous().cpu()))
    assert sum(t[2].shape[1] for t in side)==384
    return side


def fit(model,tok,coarse,data):
    gram = torch.zeros(576,128,128,device="cuda")
    stats = (torch.zeros(576,128,device="cuda"),gram,torch.zeros_like(gram))
    for i,kind,seq,tags in data:
        req = requests(tok,tags)
        with torch.no_grad():
            raw = prefill(model,seq)
            prior = score(model,raw,req)
            decoded,_ = roundtrip(coarse,raw,seq)
        for pair in decoded:
            for t in pair:
                t.requires_grad_(True)
        lp = score(model,decoded,req)
        kl = (prior.exp()*(prior-lp)).sum(-1).view(Q,T)
        loss = .5*(kl[:,:4].mean()+kl[:,4:].mean())
        assert loss.isfinite()
        loss.backward()
        with torch.no_grad():
            geometry(zip(raw,decoded),*stats)
        if i%3==0:
            print("fit",i,kind,float(loss.detach()),flush=True)
        del raw,decoded,prior,lp,loss,kl
    return allocate(stats,len(data))


@torch.no_grad()
def compare(model,tok,pairs,data):
    out = {}
    for kind in ("text","symbols"):
        report = {k:dict(first=0.,rest=0.,wire=0,tokens=0,spans=0,openings=0) for k in pairs}
        full = dict(tokens=0,spans=0,openings=0)
        for i,shard,seq,tags in data:
            if shard!=kind:
                continue
            req = requests(tok,tags)
            raw = prefill(model,seq)
            prior = score(model,raw,req)
            gold = prior.argmax(-1)
            valid = (gold==req[-1]).view(Q,T)
            def tally(m,correct):
                m["tokens"] += int(correct.sum())
                m["spans"] += int(correct.all(1).sum())
                m["openings"] += int(correct[:,:4].all(1).sum())
            tally(full,valid)
            for k,runners in pairs.items():
                decoded,wire = roundtrip(runners,raw,seq)
                lp = score(model,decoded,req)
                kl = (prior.exp()*(prior-lp)).sum(-1).view(Q,T)
                assert torch.isfinite(kl).all()
                m = report[k]
                m["wire"] += wire
                m["first"] += float(kl[:,:4].mean())/HOLD
                m["rest"] += float(kl[:,4:].mean())/HOLD
                tally(m,valid & (gold==lp.argmax(-1)).view(Q,T))
                del decoded,lp
            del raw
        for m in report.values():
            m["ratio"] = N*147456*HOLD/m["wire"]
        out[kind] = dict(full=full,**report)
        print(kind,out[kind],flush=True)
    return out


def main():
    start = time.monotonic()
    print(digest(),flush=True)
    assert harness.PROTOCOL=="agnostic:mask=normal"
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    data = samples(tok)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    assert len(data)==2*(FIT+HOLD) and len({tuple(row[2]) for row in data})==len(data)
    print("corpus",corpus,torch.cuda.get_device_name(),flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa",device_map="cuda").eval()
    model.requires_grad_(False)
    versions = [p._version for p in model.parameters()]
    coarse = get_codecs(PACK,model,tok)
    for c in coarse:
        c.enabled=False
    side = fit(model,tok,coarse,data[:2*FIT])
    assert all(p.grad is None for p in model.parameters())
    ranks = {h:a.shape[1] for h,_,a,b in side}
    hashes = stage(side)
    print("packed",hashes,ranks,flush=True)
    pairs = dict(control=get_codecs(PACK,model,tok),dual=get_codecs(DEST,model,tok))
    report = compare(model,tok,pairs,data[2*FIT:])
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions
    totals = {k:sum(r[k]["first"]+r[k]["rest"] for r in report.values()) for k in pairs}
    passed = (totals["dual"]<totals["control"] and all(r["dual"]["ratio"]>200 for r in report.values())
              and sum(r["dual"]["spans"]-r["control"]["spans"] for r in report.values())>=0)
    meta = dict(hashes=hashes,corpus=corpus,report=report,ranks=ranks,totals=totals,passed=passed,
                gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()/2**30,
                seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("advance",passed,flush=True)


if __name__=="__main__":
    main()
