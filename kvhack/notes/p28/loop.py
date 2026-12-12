"""Screen a document-specific matrix representation and reconfirm survivors on independent folds."""
import io
import json
import math
from pathlib import Path
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"solutions"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"p16"))
from replicate import inventory, t
import v28

REV = "c1899de289a04d12100db370d81485cdf75e47ca"
MODEL = "Qwen/Qwen3-0.6B"


def serialize(obj):
    buf=io.BytesIO()
    torch.save(obj,buf)
    return buf.getvalue()


def scores(model, kv, n, prompts):
    cache=DynamicCache()
    for i,(k,v) in enumerate(kv):
        cache.update(k.float(),v.float(),i)
    return [t.logp(model,cache,n,q) for q in prompts]


def run(model,tok,kind,seed,arms):
    start=time.monotonic()
    prefix,lines = t.p11.document(seed,records=112,lookups=30) if kind=="record" else inventory(seed)
    ids=tok(prefix,return_tensors="pt",add_special_tokens=False).input_ids
    n=ids.numel()
    cache=DynamicCache()
    model(input_ids=ids,past_key_values=cache,use_cache=True,logits_to_keep=1)
    kv=[(li.keys.bfloat16(),li.values.bfloat16()) for li in cache.layers]
    del cache
    raw=sum(x.numel()*x.element_size() for pair in kv for x in pair)
    before=[x._version for pair in kv for x in pair]
    archives={arm:serialize(obj) for arm,obj in v28.encode(kv,arms).items()}
    assert before==[x._version for pair in kv for x in pair]
    # Materialize held continuations after every archive has been finalized.
    prompts=[tok(lines[j],add_special_tokens=False).input_ids for j in (4,9,14,19,24,29)]
    teacher=scores(model,kv,n,prompts)
    del kv
    results={}
    for arm,blob in archives.items():
        obj=torch.load(io.BytesIO(blob),weights_only=True)
        pairs=v28.KVCompressor(None,None).decompress(obj)
        assert len(pairs)==len(model.model.layers)
        assert all(x.dtype==torch.bfloat16 and torch.isfinite(x).all() for pair in pairs for x in pair)
        assert pairs[0][0].shape[2]==(4+obj["where"].numel() if arm=="drop" else n)
        pred=scores(model,pairs,n,prompts)
        results[arm]=[t.compare(y,p,q) for y,p,q in zip(teacher,pred,prompts)]
        del pairs,pred
    return dict(seed=seed,kind=kind,n=n,raw=raw,sizes={k:len(b) for k,b in archives.items()},
                arms=results,wall=time.monotonic()-start)


def decide(rows,arms):
    report={}
    for arm in arms:
        r=t.pool([x for row in rows for x in row["arms"][arm]])
        r["ratio"]=sum(row["raw"] for row in rows)/sum(row["sizes"][arm] for row in rows)
        r["by_kind"]={row["kind"]:t.pool(row["arms"][arm])["kl"] for row in rows}
        report[arm]=r
    ref=report["drop"]
    for arm in arms[1:]:
        r=report[arm]
        r["pass"]=bool(r["kl"]<=.95*ref["kl"] and r["nll"]<=ref["nll"] and r["ratio"]>120
                       and all(r["by_kind"][k]<v for k,v in ref["by_kind"].items()))
    return report


def loop(model,tok,out):
    arms=["drop","affine","local"]
    for phase,seeds in (("screen",(181,182)),("verify1",(183,184)),("verify2",(185,186))):
        rows=[]
        for kind,seed in zip(("record","inventory"),seeds):
            r=run(model,tok,kind,seed,arms)
            rows.append(r)
            print(json.dumps(dict(phase=phase,**r),allow_nan=False),file=out,flush=True)
        result=decide(rows,arms)
        survivors=[a for a in arms[1:] if result[a]["pass"]]
        print(json.dumps(dict(phase=phase,summary=result,survivors=survivors),allow_nan=False),file=out,flush=True)
        if not survivors:
            break
        arms=["drop",*survivors]


if __name__=="__main__":
    torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,
                                               dtype=torch.float32,attn_implementation="sdpa").eval()
    with torch.no_grad(), open(sys.argv[1],"x") as out:
        loop(model,tok,out)
