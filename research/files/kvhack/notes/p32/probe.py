from pathlib import Path
import json,sys,time,hashlib
import torch,transformers
from transformers import DynamicCache
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import harness
from phrases import retained
REV="b968826d9c46dd6066d109eabc6255188de91218"
class NewPrefix:
    query_window=1
    def __init__(self,model):
        self.model=model

    @torch.no_grad()
    def compress(self,kv,queries,info):
        ids=info["input_ids"]
        pos=retained(ids)
        if pos is None:
            return [(k.clone(),v.clone()) for k,v in kv]
        cache=DynamicCache()
        n=ids.shape[-1]
        p=torch.arange(n-len(pos),n,device=ids.device)[None]
        self.model.model(input_ids=ids[:,pos],position_ids=p,past_key_values=cache,use_cache=True)
        return [(l.keys.clone(),l.values.clone()) for l in cache.layers]

def main():
    start=time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    print(torch.__version__,transformers.__version__,torch.cuda.get_device_name(),flush=True)
    todo=[]
    for n in (4096,8192,16384):
        panel=harness.load_items([n],2,"kvh",2)
        assert len(panel)==26
        todo.extend(panel[i] for i in (1,7,9,15,19,23))
    digest=hashlib.sha256("\n".join(map(harness.item_identity,todo)).encode()).hexdigest()
    tok=harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model=harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,dtype=torch.bfloat16,
                        attn_implementation="kvh",device_map="cuda",local_files_only=True).eval()
    assert (getattr(model.config,"_commit_hash",None) or REV)==REV
    full=harness.load_solution("kvhack/solutions/identity.py",None,None)
    comp=NewPrefix(model)
    rows=[]
    with open("out/pairs.jsonl","x") as f:
        for it in todo:
            group={}
            for name,encoder in (("full",full),("phrases",comp)):
                torch.cuda.reset_peak_memory_stats()
                r=harness.run_item(model,tok,encoder,full,it)
                harness.check_hooks(model)
                assert r["orig"]==147456*r["n"]
                r.update(peak=torch.cuda.max_memory_allocated()/2**30,item_hash=harness.item_identity(it))
                group[name]=r
            rows.append(group)
            print(json.dumps(group,allow_nan=False),file=f,flush=True)
            print(it["id"],r["n"],r["kept_frac"],group["full"]["score"],r["score"],flush=True)
    rep={}
    for name in ("full","phrases"):
        data=[g[name] for g in rows]
        rep[name]=dict(ratio=sum(r["orig"] for r in data)/sum(r["nbytes"] for r in data),
                       score=sum(r["score"] for r in data),worst=max(r["t_total"] for r in data),
                       peak=max(r["peak"] for r in data),wire=sum(r["nbytes"] for r in data))
    v=rep["phrases"]
    v["P"]=100*v["score"]/rep["full"]["score"]
    v["saving"]=1-v["wire"]/rep["full"]["wire"]
    v["changed"]=sum(g["phrases"]["kept_frac"]<1 for g in rows)
    result=dict(report=rep,items=digest,elapsed=time.monotonic()-start,passed=v["P"]>=95 and v["saving"]>=.1)
    print(json.dumps(result),flush=True)
    Path("out/summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=="__main__":
    main()
