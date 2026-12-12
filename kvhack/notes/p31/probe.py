"""Check a synthetic normalizer cache on source queries excluded from the fit."""
import torch
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p30 import probe

def summary(k,v,x,missing,logits):
    # x: [H,R,D], already scaled. Each row sees the entire discarded prefix.
    counts=missing.sum(-1,keepdim=True)
    repeats=counts.clamp(1,64).float()
    prior=(missing.float()[:,None] @ k).squeeze(1)/counts.clamp_min(1)
    lost=logits.masked_fill(~missing[:,None],-torch.inf)
    log_mass=lost.logsumexp(-1).masked_fill(counts==0,0.)
    y=log_mass-repeats.log()-(x @ prior[...,None]).squeeze(-1)
    gram=x.mT @ x
    lam=.1*gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-4)
    a=gram+lam[:,None,None]*torch.eye(gram.shape[-1],device=x.device)
    key=prior+torch.linalg.solve(a,x.mT @ y[...,None]).squeeze(-1)
    weight=(2*(log_mass-logits.logsumexp(-1))).softmax(-1)
    mask=lost.softmax(-1).nan_to_num()
    value=((weight[:,None,:] @ mask) @ v).squeeze(1)
    return key.bfloat16(),value.bfloat16(),counts.clamp_max(64)

def measure(k,v,q,keep):
    h,n,d=k.shape
    w=q.shape[-2]
    x=q.reshape(h,-1,w,d).transpose(1,2).reshape(h,-1,d).float()*(d**-.5)
    t=torch.arange(n,device=k.device)
    valid=t[None,:]<=torch.arange(n-w,n,device=k.device).repeat_interleave(x.shape[1]//w)[:,None]
    k,v=k.float(),v.float()
    logits=(x @ k.mT).masked_fill_(~valid[None],-torch.inf)
    target=logits.softmax(-1) @ v
    selected=logits.masked_fill(~keep[:,None],-torch.inf)
    base=selected.softmax(-1) @ v
    train=x.shape[1]//2
    key,value,m=summary(k,v,x[:,:train],~keep,logits[:,:train])
    assert (keep.sum(-1,keepdim=True)+m<=n).all()
    z=(x @ key.float()[...,None])+m.float().log()[:,None]
    p=(z-selected.logsumexp(-1,keepdim=True)).sigmoid()
    out=base*(1-p)+value.float()[:,None]*p
    err=target-base
    fixed=target-out
    return torch.stack([r.square().sum() for r in (err[:,:train],fixed[:,:train],err[:,train:],fixed[:,train:])])

if __name__=="__main__":
    probe.measure=measure
    probe.main()
    import json
    path=Path("../out/probe.json")
    result=json.loads(path.read_text())
    for arm in result["report"].values():
        arm["passed"]=arm["held_out"]>=.10 and arm["improved"]>=4
    path.write_text(json.dumps(result,indent=2,allow_nan=False))
    print("P31 predeclared test",result["report"])
