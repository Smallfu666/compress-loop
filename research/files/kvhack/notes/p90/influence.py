"""Estimate the transferable sensitivity of observable position classes on synthetic prefixes."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import harness,score
from notes.p61.prompts import load
from notes.p72 import ordinal
from notes.p75 import facts
from notes.p90.structure import classes
from solutions.v51 import rope,rope_cos_sin

COUNT = 8


def estimate(model,tok,kind,seq,tags):
    module = facts if kind=="facts" else ordinal
    request = module.request(tok,tags)
    with torch.no_grad():
        raw = prefill(model,seq)
    inputs = [x.requires_grad_(True) for pair in raw for x in pair]
    lp = score(model,raw,request)
    target = lp.detach().argmax(-1)
    nll = -lp[torch.arange(len(lp),device=lp.device),target].mean()
    gradients = torch.autograd.grad(nll,inputs)
    influence = torch.zeros(len(seq)-1,device="cuda")
    cos,sin = rope_cos_sin(len(seq),128,"cuda")
    with torch.no_grad():
        for i,(x,g) in enumerate(zip(inputs,gradients)):
            y = x[0,:,1:].transpose(0,1).float()
            if i%2==0:
                y = rope(y,cos[1:],sin[1:],inverse=True)
            scale = y.var(0,unbiased=False).mean(1)
            influence += (g[0,:,1:].float().square().sum(2)*scale[:,None]).sum(0)
    assert torch.isfinite(influence).all() and influence.sum()>0
    c = torch.tensor(classes(tok,seq))
    return c,(influence/influence.sum()).cpu().double()


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    model,tok = load()
    versions = [p._version for p in model.parameters()]
    def data(seed):
        return ordinal.records(tok,COUNT,seed)+facts.examples(tok,COUNT,seed+1)
    train,held = data(901),data(903)
    assert len({tuple(s) for _,s,_ in train+held})==len(train+held)==6*COUNT
    mass,count = torch.zeros(32,dtype=torch.float64),torch.zeros(32,dtype=torch.float64)
    for item in train:
        c,w = estimate(model,tok,*item)
        mass += torch.bincount(c,weights=w*len(c),minlength=32)
        count += torch.bincount(c,minlength=32)
    # 256 uniform pseudo-observations per group, exact tie sharing at the threshold.
    weights = (mass+256)/(count+256)
    print("prior frozen",weights.tolist(),flush=True)
    report = {}
    for item in held:
        c,w = estimate(model,tok,*item)
        pred = weights[c]
        k = len(c)//5
        bound = pred.topk(k).values[-1]
        high,tie = pred>bound,pred==bound
        captured = w[high].sum()+(k-high.sum())/tie.sum()*w[tie].sum()
        values = [float(captured)]
        for flag in (1,2,4,8,16):
            m = (c&flag)!=0
            values.extend([float(m.float().mean()),float(w[m].sum())])
        report.setdefault(item[0],[]).append(values)
    means = {k:torch.tensor(v).mean(0).tolist() for k,v in report.items()}
    cover = [r[0] for r in means.values()]
    assert len(cover)==3 and all(len(v)==COUNT for v in report.values())
    harness.check_hooks(model)
    assert all(w.grad is None for w in model.parameters()) and [p._version for p in model.parameters()]==versions
    result = dict(weights=weights.tolist(),held=means,
                  columns="top20 coverage, then share and mass for boundary, previous-boundary, digit, rarity, next-digit",
                  passed=min(cover)>.22 and sum(cover)/3>.32,
                  corpus=hashlib.sha256(str(train+held).encode()).hexdigest(),gpu=torch.cuda.get_device_name(),
                  peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    Path("out/summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result,flush=True)


if __name__=="__main__":
    main()
