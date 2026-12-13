"""Measure transfer of head influence. No submission assets, evaluation rows or corpus downloads."""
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

COUNT = 8


def estimate(model,tok,kind,seq,tags):
    module = facts if kind=="facts" else ordinal
    req = module.request(tok,tags)
    with torch.no_grad():
        raw = prefill(model,seq)
        scale = torch.stack([v[0,:,1:].float().var(1,unbiased=False).mean(1) for _,v in raw])
    values = [v.requires_grad_(True) for _,v in raw]
    lp = score(model,raw,req)
    # Predict the teacher's own mode. Every token contributes, independently of gold agreement.
    target = lp.detach().argmax(-1)
    nll = -lp[torch.arange(len(lp),device=lp.device),target].mean()
    gradients = torch.autograd.grad(nll,values)
    influence = torch.stack([g[0,:,1:].float().square().sum((1,2)) for g in gradients])*scale
    assert influence.shape==(36,8) and torch.isfinite(influence).all() and influence.sum()>0
    return influence.flatten()/influence.sum()


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    model,tok = load()
    versions = [p._version for p in model.parameters()]
    def docs(seed):
        return ordinal.records(tok,COUNT,seed)+facts.examples(tok,COUNT,seed+1)
    train,held = docs(881),docs(883)
    assert len({tuple(s) for _,s,_ in train+held})==len(train+held)==6*COUNT
    def average(data):
        sets = {}
        for item in data:
            sets.setdefault(item[0],[]).append(estimate(model,tok,*item))
        assert all(len(x)==COUNT for x in sets.values())
        return {name:torch.stack(x).mean(0) for name,x in sets.items()}
    assigned = average(train)
    ranks = torch.stack(list(assigned.values())).mean(0).topk(36).indices
    learned = sorted(ranks.tolist())
    assert len(set(learned))==36
    print("selection frozen",learned,flush=True)
    independent = average(held)
    def fractions(parts):
        return {name:float(m[ranks].sum()) for name,m in parts.items()}
    capture = fractions(independent)
    harness.check_hooks(model)
    assert all(w.grad is None for w in model.parameters()) and [p._version for p in model.parameters()]==versions
    result = dict(learned=learned,train=fractions(assigned),held=capture,passed=min(capture.values())>.30,
                  corpus=hashlib.sha256(str(train+held).encode()).hexdigest(),gpu=torch.cuda.get_device_name(),
                  peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    Path("out/summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result,flush=True)


if __name__=="__main__":
    main()
