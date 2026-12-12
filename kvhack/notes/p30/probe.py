"""Fit a dual ridge residual with only prefill queries, test unseen later queries on NCHC."""
import json, sys, time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness, items, REV, validate

def measure(k,v,q,keep):
    # The first three dimensions are KV head, query time, query head within the GQA group.
    h,n,d=k.shape
    w=q.shape[-2]
    q=q.reshape(h,-1,w,d).transpose(1,2).reshape(h,-1,d).float()
    t=torch.arange(n,device=k.device)
    valid=t[None,:]<=torch.arange(n-w,n,device=k.device).repeat_interleave(q.shape[1]//w)[:,None]
    logits=(q @ k.float().mT)*(d**-.5)
    logits.masked_fill_(~valid[None], -torch.inf)
    v=v.float()
    target=logits.softmax(-1) @ v
    a=logits.masked_fill_(~keep[:,None],-torch.inf).softmax(-1)
    err=target-a @ v
    train=a.shape[1]//2
    x=a[:,:train].clone()
    # Do not repair through the four attention sinks or the protected tail.
    x[:,:,:4]=0
    x[:,:,-128:]=0
    gram=x @ x.mT
    lam=.1*gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-5)
    fit=torch.linalg.solve(gram+lam[:,None,None]*torch.eye(train,device=k.device),err[:,:train])
    delta=x.mT @ fit
    bound=.25*v.norm(dim=-1,keepdim=True)
    delta=delta*(bound/delta.norm(dim=-1,keepdim=True).clamp_min(1e-9)).clamp_max(1)
    fixed=err-a @ delta
    return torch.stack([r.square().sum() for r in (err[:,:train],fixed[:,:train],err[:,train:],fixed[:,train:])])

class Done(Exception):
    pass

class Probe:
    query_window=64
    def __init__(self,base):
        self.base=base
        self.observe_prefill=base.observe_prefill

    def compress(self,kv,queries,info):
        n=info["context_length"]
        scores=self.base._scores(kv)
        self.base.seen.clear()
        self.rows={}
        for keep in (.11,.17):
            self.base.keep=keep
            mask=torch.nn.functional.pad(self.base._select(scores,4,n-4,128),(4,0),value=True)
            data=torch.stack([measure(k[0],v[0],q[0],m) for (k,v),q,m in zip(kv,queries,mask)])
            assert torch.isfinite(data).all()
            self.rows[keep]=data.double().sum(0).tolist()
        raise Done

@torch.no_grad()
def main():
    assert harness.PROTOCOL=="agnostic:mask=normal"
    validate(Path("control"),Path("../out"))
    tok=harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model=harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,dtype=torch.bfloat16,
                        attn_implementation="kvh",device_map="cuda",local_files_only=True).eval()
    probe=Probe(harness.load_solution("control/compress.py",model,tok))
    docs={}
    for shard,it in items("primary"):
        if shard in docs:continue
        t=time.monotonic()
        try:
            harness.run_item(model,tok,probe,None,it)
            raise AssertionError("expected no decode")
        except Done:
            harness.check_hooks(model)
        docs[shard]=dict(sse=probe.rows,seconds=time.monotonic()-t,item=harness.item_identity(it))
        print(shard,docs[shard],flush=True)
    assert len(docs)==5
    report={}
    for rate in (.11,.17):
        vals=[r["sse"][rate] for r in docs.values()]
        a,b,c,d=map(sum,zip(*vals))
        wins=sum(r[3]<r[2] for r in vals)
        report[rate]=dict(train=1-b/a,held_out=1-d/c,improved=wins,passed=(wins>=4 and d<=.95*c))
    result=dict(gpu=torch.cuda.get_device_name(),docs=docs,report=report,worst=max(r["seconds"] for r in docs.values()))
    print(result["report"],flush=True)
    Path("../out/probe.json").write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
