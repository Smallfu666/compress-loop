"""Use source-only vocabulary gradients to rank KV rows. Only a scratch mask has gradients."""
from pathlib import Path
import sys,time,json
import torch
from transformers import DynamicCache
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import harness, REV, items, validate
from notes.p30.probe import Done

def predict(model,kv,ids,bias):
    n=kv[0][0].shape[2]
    q=ids.numel()
    dev=ids.device
    cache=DynamicCache()
    for i,(k,v) in enumerate(kv):
        cache.update(k.detach(),v.detach(),i)
    row=torch.arange(q,device=dev)
    local=(row[:,None]>=row[None]) & (row[:,None]//12==row[None]//12)
    dtype=kv[0][0].dtype
    bottom=torch.finfo(dtype).min
    local_mask=torch.zeros((q,q),device=dev,dtype=dtype).masked_fill_(~local,bottom)
    heads=model.config.num_attention_heads
    def mask(layer):
        def replace(module,args,kwargs):
            prefix=bias[layer].to(dtype).repeat_interleave(heads//bias.shape[1],dim=0)
            m=torch.cat((prefix[:,None,:].expand(-1,q,-1),local_mask[None].expand(heads,-1,-1)),dim=-1)
            kwargs["attention_mask"]=m[None]
            return args,kwargs
        return replace
    handles=[]
    try:
        for i,layer in enumerate(model.model.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(mask(i),with_kwargs=True))
        out=model(input_ids=ids,past_key_values=cache,position_ids=(n+row)[None],use_cache=True)
        return out.logits[0,row%12>=4].float().log_softmax(-1)
    finally:
        for hook in handles:
            hook.remove()

def kl(p,q):
    return (p.exp()*(p-q)).sum(-1).mean()

def top(score,count):
    order=score.argsort(-1,descending=True)
    which=torch.arange(score.shape[-1],device=score.device)<count
    return torch.zeros_like(score,dtype=torch.bool).scatter_(-1,order,which)

def optimize(model,kv,train,ref,chosen,scores):
    n=chosen.shape[-1]
    pos=torch.arange(n,device=scores.device)
    forced=(pos<4)|(pos>=n-128)
    body=chosen & ~forced
    count=body.sum(-1,keepdim=True)
    free=count//4
    core=top(scores.masked_fill(~body,-torch.inf),count-free)|forced
    with torch.enable_grad():
        gate=torch.where(core,0.,-3.).requires_grad_(True)
        logits=predict(model,kv,train,gate)
        loss=kl(ref,logits)
        grad,=torch.autograd.grad(loss,gate)
    assert torch.isfinite(grad).all()
    priority=torch.where(grad<0,-grad,1e-9*(scores.sigmoid()-1))
    restore=core|top(priority.masked_fill(core,-torch.inf),free)
    assert torch.equal(chosen.sum(-1),restore.sum(-1))
    return restore

class Probe:
    query_window=1
    def __init__(self,base,model):
        self.codec=base
        self.model=model
        self.observe_prefill=base.observe_prefill

    @torch.no_grad()
    def compress(self,kv,queries,info):
        s=self.codec._scores(kv)
        self.codec.seen.clear()
        n=s.shape[-1]
        start=torch.linspace(16,n-16,8,device=s.device).round().long()
        ix=start[:,None]+torch.arange(12,device=s.device)
        assert ix.unique().numel()==96
        chunks=info["input_ids"].reshape(-1)[ix]
        train,hold=(chunks[i::2].reshape(1,-1) for i in (0,1))
        train_ref=predict(self.model,kv,train,torch.zeros_like(s))
        hold_ref=predict(self.model,kv,hold,torch.zeros_like(s))
        self.result={}
        for rate in (.055,.11):
            self.codec.keep=rate
            base=torch.nn.functional.pad(self.codec._select(s,4,n-4,128),(4,0),value=True)
            better=optimize(self.model,kv,train,train_ref,base,s)
            vals=[float(kl(hold_ref,predict(self.model,kv,hold,torch.where(m,0.,-1e5)))) for m in (base,better)]
            self.result[rate]=dict(plain=vals[0],gated=vals[1],moved=int((better&~base).sum()))
        raise Done

@torch.no_grad()
def main():
    assert harness.PROTOCOL=="agnostic:mask=normal"
    validate(Path("control"),Path("../out"))
    tok=harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model=harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,dtype=torch.bfloat16,
                    attn_implementation="kvh",device_map="cuda",local_files_only=True).eval()
    enc=Probe(harness.load_solution("control/compress.py",model,tok),model)
    versions=[p._version for p in model.parameters()]
    docs={}
    for shard,it in items("primary"):
        if shard in docs: continue
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        try:
            harness.run_item(model,tok,enc,None,it)
            raise AssertionError("unexpected decode")
        except Done:
            harness.check_hooks(model)
        assert all(p.grad is None for p in model.parameters())
        assert [p._version for p in model.parameters()]==versions
        docs[shard]=dict(kl=enc.result,seconds=time.monotonic()-start,item=harness.item_identity(it),
                         peak=torch.cuda.max_memory_allocated()/2**30)
        print(shard,docs[shard],flush=True)
    assert len(docs)==5
    report={}
    peak=max(r["peak"] for r in docs.values())
    worst=max(r["seconds"] for r in docs.values())
    for rate in (.055,.11):
        rows=[v["kl"][rate] for v in docs.values()]
        wins=sum(r["gated"]<r["plain"] for r in rows)
        gain=1-sum(r["gated"] for r in rows)/sum(r["plain"] for r in rows)
        report[rate]=dict(improved=wins,gain=gain,passed=bool(wins>=4 and gain>=.05 and peak<=29 and worst<30))
    result=dict(docs=docs,report=report,gpu=torch.cuda.get_device_name(),worst=worst,peak=peak)
    print(report,peak,worst)
    Path("../out/probe.json").write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=="__main__":
    main()
