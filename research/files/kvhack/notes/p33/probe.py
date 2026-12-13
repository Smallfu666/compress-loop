"""Restore rows only when the counterfactual one-row attention output is better."""
import json,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p30 import probe as common
from notes.p29.screen import harness, items, REV, validate

def spread(n,dev):
    return torch.linspace(128,n-33,64,device=dev).round().long()

def outputs(q,k,v,t):
    h,n,d=k.shape
    x=q.reshape(h,-1,len(t),d).transpose(1,2).reshape(h,-1,d).float()*(d**-.5)
    valid=torch.arange(n,device=t.device)[None]<=t.repeat_interleave(q.shape[0]//h)[:,None]
    logits=(x @ k.float().mT).masked_fill_(~valid[None],-torch.inf)
    return logits,logits.softmax(-1) @ v.float()

def visible(logits,v,mask):
    restricted=logits.masked_fill(~mask[:,None],-torch.inf)
    return restricted.softmax(-1) @ v.float()

def compare(k,v,q,t,keep,s):
    h,n,d=k.shape
    v=v.float()
    forced=torch.arange(n,device=k.device)
    forced=(forced<4)|(forced>=n-128)
    body=keep & ~forced
    budget=body.sum(-1,keepdim=True)
    spare=budget//4
    def top(score,count):
        idx=score.argsort(-1,descending=True)
        ranked=torch.arange(n,device=k.device)[None]<count
        return torch.zeros_like(keep).scatter_(1,idx,ranked)
    core=top(s.masked_fill(~body,-torch.inf),budget-spare)|forced
    logits,target=outputs(q[:,:64],k,v,t[:64])
    restricted=logits.masked_fill(~core[:,None],-torch.inf)
    b=restricted.softmax(-1) @ v
    err=target-b
    alpha=(logits-restricted.logsumexp(-1,keepdim=True)).sigmoid()
    dot=err @ v.mT-(err*b).sum(-1,keepdim=True)
    diff2=(b.square().sum(-1,keepdim=True)+v.square().sum(-1)[:,None]-2*(b @ v.mT)).clamp_min_(0)
    gain=alpha*(2*dot-alpha*diff2)
    del logits,restricted,target,b,err,alpha,dot,diff2
    test,y=outputs(q[:,64:],k,v,t[64:])
    variants=[keep]
    for rank in (gain.sum(1),gain.amax(1)):
        # Break ties with the original score when no positive evidence exists.
        key=torch.where(rank>0,rank,1e-8*(s.sigmoid()-1))
        proposed=core|top(key.masked_fill(core,-torch.inf),spare)
        assert torch.equal(proposed.sum(-1),keep.sum(-1)) and proposed[:,forced].all()
        variants.append(proposed)
    return torch.stack([(y-visible(test,v,m)).square().sum() for m in variants])

class Probe:
    query_window=1
    def __init__(self,codec):
        self.codec=codec
        self.saved={}
    def observe_prefill(self,l,h,q,k,v):
        self.codec.observe_prefill(l,h,q,k,v)
        n=q.shape[2]
        self.t=torch.cat([spread(n,q.device),torch.arange(n-32,n,device=q.device)])
        self.saved[l]=q[0,:,self.t].clone()
    def compress(self,kv,queries,info):
        n=info["context_length"]
        s=self.codec._scores(kv)
        self.codec.seen.clear()
        self.result={}
        for rate in (.07,.11):
            self.codec.keep=rate
            mask=torch.nn.functional.pad(self.codec._select(s,4,n-4,128),(4,0),value=True)
            vals=torch.stack([compare(k[0],v[0],self.saved[l],self.t,mask[l],s[l]) for l,(k,v) in enumerate(kv)])
            assert torch.isfinite(vals).all()
            self.result[rate]=vals.double().sum(0).tolist()
        self.saved.clear()
        raise common.Done

@torch.no_grad()
def main():
    assert harness.PROTOCOL=="agnostic:mask=normal"
    validate(Path("control"),Path("../out"))
    tok=harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model=harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,dtype=torch.bfloat16,
                    attn_implementation="kvh",device_map="cuda",local_files_only=True).eval()
    enc=Probe(harness.load_solution("control/compress.py",model,tok))
    docs={}
    for shard,it in items("primary"):
        if shard in docs:continue
        t=time.monotonic()
        try:
            harness.run_item(model,tok,enc,None,it)
            raise AssertionError("unexpected decode")
        except common.Done:
            harness.check_hooks(model)
        docs[shard]=dict(sse=enc.result,seconds=time.monotonic()-t,item=harness.item_identity(it))
        print(shard,docs[shard],flush=True)
    assert len(docs)==5
    report={}
    for rate in (.07,.11):
        vals=[r["sse"][rate] for r in docs.values()]
        totals=list(map(sum,zip(*vals)))
        for i,objective in enumerate(("sum","max"),1):
            wins=sum(r[i]<r[0] for r in vals)
            delta=1-totals[i]/totals[0]
            report[f"{rate}-{objective}"]=dict(held_out=delta,improved=wins,passed=(wins>=4 and delta>=.05))
    result=dict(gpu=torch.cuda.get_device_name(),docs=docs,report=report,worst=max(r["seconds"] for r in docs.values()))
    print(report,flush=True)
    Path("../out/probe.json").write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
