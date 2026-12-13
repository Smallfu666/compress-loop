"""Estimate within-head eigendirections, then train the preconditioned analysis basis."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill, fit, WIDTH, COUNT, SKIP
from notes.p54.probe import REV, N, OUT, harness, request, score
from notes.p55.train import get_codecs, roundtrip
from notes.p58.fit import build as original, geometry
from notes.p58.prompts import samples, requests, Q, T
from solutions import v51
from tools.sens import wikitext_segments

SRC = Path.cwd().parents[1]/"p58-fit/kvhack/corrected"
CODE = "4d4c5a78dd1f7c5c12a4aebbdb5d3f33a4b7160497956255c320e434d6643c4c"
ASSET = "c789fba6948b0ad23d23fa6fca68acd1f2c033e1d4d7e5f7bda7a7e11864c790"
FIT = 12


def control(budget):
    blob = original()
    assert hashlib.sha256(blob).hexdigest()==CODE and (SRC/"compress.py").read_bytes()==blob
    assert blob.count(b"593 - 171000/n")==1 and budget in (593,352)
    return blob.replace(b"593 - 171000/n", str(budget).encode()+b" - 171000/n")


def build(budget):
    code = control(budget)
    transforms = Path("notes/p60/metric.py.in").read_bytes()
    patches = (
        (b"        self.blocks = []",b"        self.blocks = []\n        self.transforms = [[(u.float(),w.float()) for u,w in block['axes']] for block in raw]"),
        (b"    def analyze(self, kv):",transforms+b"\n    def analyze(self, kv):"),
        (b"ck = k @ uk.T",b"ck = self.transform(k,b,0,False) @ uk.T"),
        (b"cv = v @ uv.T",b"cv = self.transform(v,b,1,False) @ uv.T"),
        (b"y.mul_(std).add_(mu)",b"y = self.transform(y,b,j,True).mul_(std).add_(mu)"),
    )
    for old,new in patches:
        assert code.count(old)==1
        code = code.replace(old,new)
    return code


def metric(model,tok,runners,data):
    gram = torch.zeros(576,128,128,device="cuda")
    mu = torch.zeros(576,128,device="cuda")
    g = torch.zeros_like(gram)
    for i,kind,seq,tags in data:
        req = requests(tok,tags) if i%3 else request(tok,seq,i+60)
        with torch.no_grad():
            raw = prefill(model,seq)
            teacher = score(model,raw,req)
            decoded,_ = roundtrip(runners,raw,seq)
        for pair in decoded:
            for t in pair:
                t.requires_grad_(True)
        lp = score(model,decoded,req)
        kl = (teacher.exp()*(teacher-lp)).sum(-1)
        if i%3:
            x = kl.view(Q,T)
            loss = .4*x[:,:4].mean()+.6*x[:,4:].mean()
        else:
            loss = kl.mean()
        assert loss.isfinite()
        loss.backward()
        with torch.no_grad():
            geometry(zip(raw,decoded),mu,gram,g)
        del raw,decoded,teacher,lp,kl
        if i%3==1:
            print("metric",i,kind,float(loss.detach()),flush=True)
    return g.view(36,2,8,128,128)/len(data)


def axes_for(metric,scale):
    # Each head shares one scalar standard deviation. Gradients transform covariantly.
    g = metric.reshape(144,128,128)*scale[:,None,None].square()
    eig,axes = torch.linalg.eigh(g)
    e = eig.clamp_min(0)
    weights = (e/e.mean().clamp_min(1e-16)).clamp_min(1e-8).pow(.20)
    weights = (weights/weights.mean()).clamp(.50,2.80)
    assert torch.isfinite(weights).all() and torch.isfinite(axes).all()
    return axes.half().contiguous(),weights.half().contiguous()


def update(state,axes,kv,block,rotation,metric):
    transformed = []
    for j in range(2):
        x = v51.features(kv,block,j,rotation,SKIP)
        if j not in state:
            m = x.mean(0)
            scale = (x-m).view(len(x),144,128).square().mean((0,2)).sqrt().clamp_min(1e-5)
            state[j] = [m,scale.repeat_interleave(128),torch.zeros_like(m)]
            axes.append(axes_for(metric[:,j],scale))
        m,s,total = state[j]
        x.sub_(m).div_(s)
        total.add_(x.sum(0))
        u,w = axes[j]
        y = x.view(len(x),144,128).transpose(0,1) @ u.float()
        transformed.append((y*w.float()[:,None]).transpose(0,1).reshape(len(x),-1))
    for key,i,j in (("kk",0,0),("kv",0,1),("vv",1,1)):
        if key not in state:
            state[key] = torch.zeros(18432,18432,device="cuda")
        state[key].addmm_(transformed[i].T,transformed[j])


@torch.no_grad()
def finish(state,axes):
    centers = []
    for j,(u,w) in enumerate(axes):
        # The covariance builder expects the coordinate sums in its own frame.
        m,s,total = state[j]
        centers.append(m+s*(total/(COUNT*(WIDTH-SKIP))))
        state[j][2] = ((total.view(144,1,128) @ u.float())[:,0]*w.float()).flatten()
    result = fit(state)[1]
    result.update(mk=centers[0],mv=centers[1],axes=axes)
    return result


@torch.no_grad()
def train(model,tok,g):
    data = wikitext_segments(tok,COUNT,WIDTH)
    rotation = v51.rope_cos_sin(WIDTH,128,"cuda")
    states,axes = [{},{}],[[],[]]
    for i,seq in enumerate(data):
        raw = prefill(model,seq)
        for b in range(2):
            update(states[b],axes[b],raw,b,rotation,g[18*b:18*b+18])
        del raw
        if i%16==15:
            print("cov",i+1,flush=True)
    return [finish(s,a) for s,a in zip(states,axes)]


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    assert hashlib.sha256((SRC/"assets.pt").read_bytes()).hexdigest()==ASSET
    codes = [build(budget) for budget in (593,352)]
    for code in codes:
        compile(code,"compress.py","exec")
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    data = samples(tok,start=440,count=FIT,seed=60)
    corpus = hashlib.sha256(str(data).encode()).hexdigest()
    print(corpus,torch.cuda.get_device_name(),flush=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa",device_map="cuda").eval()
    model.requires_grad_(False)
    versions = [p._version for p in model.parameters()]
    g = metric(model,tok,get_codecs(SRC,model,tok),data)
    assert all(p.grad is None for p in model.parameters())
    blocks = train(model,tok,g)
    folder = Path("metric")
    folder.mkdir()
    torch.save(blocks,folder/"assets.pt")
    raw = (folder/"assets.pt").read_bytes()
    assert len(raw)<100<<20
    harness.check_hooks(model)
    assert [p._version for p in model.parameters()]==versions
    meta = dict(corpus=corpus,assets=hashlib.sha256(raw).hexdigest(),asset_bytes=len(raw),
                code=[hashlib.sha256(c).hexdigest() for c in codes],passed=True,
                peak=torch.cuda.max_memory_allocated()/2**30,gpu=torch.cuda.get_device_name(),
                seconds=time.monotonic()-start)
    (OUT/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(meta,flush=True)


if __name__=="__main__":
    main()
