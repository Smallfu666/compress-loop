"""Test whether coarse regions predict the influence of individual KV rows at a tiny patch budget."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import harness,score,REV
from notes.p72 import ordinal
from notes.p75 import facts
from solutions.v51 import rope,rope_cos_sin

PRIOR = [25,26,27,28,29,31,32,33,34,35,45,46,75,102,106,107,122,133,137,147,155,158,163,165,167,170,173,179,181,185,191,197,199,207,234,256]
COUNT = 8


@torch.no_grad()
def rank(raw,queries):
    first,second = [],[]
    for (k,_),q in zip(raw,queries):
        h = q[0].reshape(8,-1,128).float()
        w = (h@k[0,:,:-128].float().transpose(1,2)/128**.5).softmax(-1)
        first.append(w[:,::2,1:].mean(1))
        second.append(w[:,1::2,1:].mean(1))
    a,b = torch.cat(first),torch.cat(second)
    n = a.size(1)
    def pool(x):
        pad = x.new_zeros((288,31))
        y = torch.cat((pad,x,pad),1).double().cumsum(1)
        y = torch.cat((y.new_zeros((288,1)),y),1)
        return (y[:,63:]-y[:,:-63]).float()
    block = pool(a)
    admitted = torch.zeros_like(b,dtype=torch.bool)
    admitted.scatter_(1,block.topk(n//5,1).indices,True)
    focus = b.masked_fill(~admitted,0)
    weighted = focus.clone()
    weighted[PRIOR] *= 2
    budget = 288*(n+128)//1000
    def top(x):
        assert x.size()==(288,n)
        v,i = x.flatten().topk(budget)
        assert v.min()>0
        return i//n,i%n
    return {k:top(x) for k,x in dict(point=a+b,window=pool(a+b),two=focus,weighted=weighted).items()}


def measure(model,tok,kind,seq,tags):
    module = facts if kind=="facts" else ordinal
    request = module.request(tok,tags)
    harness.ST.update(mode="prefill",W=128,queries={},masks={})
    with torch.no_grad():
        raw = prefill(model,seq)
        choices = rank(raw,[harness.ST["queries"][i] for i in range(36)])
    inputs = [x.requires_grad_(True) for pair in raw for x in pair]
    lp = score(model,raw,request)
    target = lp.detach().argmax(-1)
    nll = -lp[torch.arange(len(lp),device=lp.device),target].mean()
    gradients = torch.autograd.grad(nll,inputs)
    harness.ST.update(queries={})
    influence = torch.zeros(288,len(seq)-1,device="cuda")
    cos,sin = rope_cos_sin(len(seq),128,"cuda")
    with torch.no_grad():
        for i,(x,g) in enumerate(zip(inputs,gradients)):
            y = x[0,:,1:].transpose(0,1).float()
            if i%2==0:
                y = rope(y,cos[1:],sin[1:],inverse=True)
            scale = y.var(0,unbiased=False).mean(1)
            l = i//2
            influence[8*l:8*l+8] += g[0,:,1:].float().square().sum(2)*scale[:,None]
    assert torch.isfinite(influence).all() and influence.sum()>0
    influence.div_(influence.sum())
    return {k:float(influence[h,t].sum()) for k,(h,t) in choices.items()}


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    versions = [p._version for p in model.parameters()]
    data = ordinal.records(tok,COUNT,941)+facts.examples(tok,COUNT,942)
    assert len({tuple(s) for _,s,_ in data})==3*COUNT
    report = {}
    for item in data:
        scores = measure(model,tok,*item)
        for k,s in scores.items():
            means = report.setdefault(k,{})
            means[item[0]] = means.get(item[0],0)+s/COUNT
    pooled = {k:sum(v.values())/3 for k,v in report.items()}
    method = max(("two","weighted"),key=pooled.get)
    passed = (pooled[method]>max(pooled["point"],pooled["window"]) and pooled[method]>=.03
              and min(report[method].values())>.01)
    harness.check_hooks(model)
    assert all(w.grad is None for w in model.parameters()) and [p._version for p in model.parameters()]==versions
    result = dict(report=report,pooled=pooled,method=method,passed=passed,
                  corpus=hashlib.sha256(str(data).encode()).hexdigest(),gpu=torch.cuda.get_device_name(),
                  peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    Path("out/summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result,flush=True)


if __name__=="__main__":
    main()
