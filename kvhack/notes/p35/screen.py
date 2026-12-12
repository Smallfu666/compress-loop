"""Asset-free eviction stress test with exact BF16 archive measurement."""
from pathlib import Path
import hashlib,json,sys,time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import harness
from notes.p29.screen import REV

def unrotate(x,t):
    d=x.shape[-1]
    omega=1e6**(-torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d)
    theta=t[:,None]*omega
    a,b=x.float().chunk(2,-1)
    return torch.cat((a*theta.cos()+b*theta.sin(),b*theta.cos()-a*theta.sin()),dim=-1)

def leverage(x,weight):
    z=x-x.mean(1,keepdim=True)
    z=torch.nn.functional.normalize(z,dim=-1)
    a=z*weight.sqrt()[...,None]
    gram=a.mT @ a
    lam=.01*gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-4)
    inv=torch.linalg.solve(gram+lam[:,None,None]*torch.eye(x.size(-1),device=x.device),a.mT)
    return (inv.mT*a).sum(-1)

class Geometry:
    query_window=128
    def __init__(self,mode):
        self.mode=mode
    @torch.no_grad()
    def compress(self,kv,queries,info):
        n=info["context_length"]
        count=max(132,4+round((n-4)*.055))
        t=torch.arange(n,device=kv[0][0].device)
        out=[]
        for (k,v),q in zip(kv,queries):
            h,d=k.shape[1],k.shape[-1]
            key=unrotate(k[0],t)
            if self.mode=="keys":
                score=leverage(key,torch.ones_like(key[...,0]))
            else:
                query=unrotate(q[0],t[-128:]).reshape(h,-1,128,d).mean(2)
                # Average rotations of future queries around the original right boundary.
                future=t[-64:]+64
                anchors=unrotate(query[:,:,None,:],-future).mean(2)
                align=torch.nn.functional.normalize(anchors,dim=-1) @ torch.nn.functional.normalize(k[0].float(),dim=-1).mT
                align=align.amax(1)
                wt=((align-align.mean(-1,keepdim=True))/align.std(-1,keepdim=True).clamp_min(1e-5)).clamp(-5,5).exp()
                score=wt if self.mode=="align" else leverage(v[0].float(),wt)
            score[:,:4]=torch.inf
            score[:,-128:]=torch.inf
            idx=score.topk(count,dim=-1).indices.sort(-1).values
            index=idx[None,:,:,None].expand(1,h,count,d)
            out.append((k.gather(2,index),v.gather(2,index)))
        return out

@torch.no_grad()
def main():
    start=time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    todo=[]
    for n in (4096,8192,16384):
        panel=harness.load_items([n],2,"kvh",6)
        assert len(panel)==26
        todo.extend(panel[i] for i in (1,9,15,23))
    digest=hashlib.sha256("\n".join(map(harness.item_identity,todo)).encode()).hexdigest()
    tok=harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model=harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,dtype=torch.bfloat16,
                        attn_implementation="kvh",device_map="cuda",local_files_only=True).eval()
    assert (getattr(model.config,"_commit_hash",None) or REV)==REV
    full=harness.load_solution("kvhack/solutions/identity.py",None,None)
    arms={"full":full,**{m:Geometry(m) for m in ("keys","align","values")}}
    rows=[]
    with open("out/pairs.jsonl","x") as f:
        for it in todo:
            group={}
            for arm,enc in arms.items():
                torch.cuda.reset_peak_memory_stats()
                r=harness.run_item(model,tok,enc,full,it)
                harness.check_hooks(model)
                assert r["orig"]==147456*r["n"]
                r.update(peak=torch.cuda.max_memory_allocated()/2**30,item_hash=harness.item_identity(it))
                group[arm]=r
            for key in ("nbytes","kept_frac","item_hash"):
                assert len({group[a][key] for a in ("keys","align","values")})==1
            rows.append(group)
            print(json.dumps(group,allow_nan=False),file=f,flush=True)
            print(it["id"],r["n"],[g["score"] for g in group.values()],flush=True)
    rep={}
    for name in arms:
        data=[g[name] for g in rows]
        rep[name]=dict(ratio=sum(r["orig"] for r in data)/sum(r["nbytes"] for r in data),
                       score=sum(r["score"] for r in data),worst=max(r["t_total"] for r in data),
                       peak=max(r["peak"] for r in data),wire=sum(r["nbytes"] for r in data))
        rep[name]["P"]=100*rep[name]["score"]/rep["full"]["score"]
    result=dict(report=rep,items=digest,elapsed=time.monotonic()-start)
    print(json.dumps(result),flush=True)
    Path("out/summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=="__main__":
    main()
