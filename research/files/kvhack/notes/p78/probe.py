"""Measure transfer from source-only synthetic echoes to held queries. No benchmark inputs."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import N,OUT,harness,score
from notes.p55.train import get_codecs
from notes.p56.fit import transmit
from notes.p60.basis import control,ASSET
from notes.p61 import prompts
from notes.p61.fit import SRC,CODE
from notes.p61.clean import clean_data
from notes.p75 import facts
from notes.p76.probe import probe

COUNT = 8
BATCH = 24


def echo(tok,seq):
    head = tok("\nCopy the passage exactly starting with the following excerpt.<|im_end|>\n"
               "<|im_start|>assistant\n<think>\n\n</think>\n\n",add_special_tokens=False).input_ids
    tokens,target,labels = [],[],[]
    for i in range(BATCH):
        cursor = (2*i+1)*len(seq)//(2*BATCH)
        tokens += head+seq[cursor:cursor+16]
        target.extend(range(len(tokens)-1,len(tokens)+7))
        labels += seq[cursor+16:cursor+24]
        tokens += labels[-8:]
    w = len(head)+24
    assert len(tokens)==w*BATCH and len(labels)==8*BATCH
    gpu = lambda x:torch.tensor(x,device="cuda")
    idx = torch.arange(len(tokens),device="cuda")
    group = idx//w
    causal = (group[:,None]==group[None,:]).tril()
    assert torch.equal(causal.sum(1),idx%w+1)
    mask = torch.zeros((1,1,len(idx),N+len(idx)),device="cuda",dtype=torch.bfloat16)
    mask[0,0,:,N:].masked_fill_(~causal,torch.finfo(mask.dtype).min)
    return gpu(tokens)[None],(N+idx%w)[None],mask,gpu(target),gpu(labels)


@torch.no_grad()
def packet(raw,weights):
    ids = weights.flatten().topk(weights.numel()//8192).indices
    n = N-1
    head,offset = ids//n,ids%n+1
    fused = torch.stack([x[0] for pair in raw for x in pair],0)
    bits = fused[head//8,head%8,offset].contiguous()
    return ids.int().cpu(),bits.cpu()


@torch.no_grad()
def receive(dec,obj):
    original,(ids,rows) = obj
    out = dec.decompress(original)
    n = out[0][0].shape[2]-1
    # This diagnostic may batch the patch independently of model execution.
    table = torch.stack([x[0] for pair in out for x in pair],0)
    ids = ids.long().cuda()
    head = ids//n
    table[head//8,head%8,ids%n+1] = rows.cuda()
    return [(table[2*l][None],table[2*l+1][None]) for l in range(36)]


def encode(model,tok,pair,seq):
    with torch.no_grad():
        raw = prefill(model,seq)
        obj,wire = transmit(pair[0].compress(raw,[],{}))
        decoded = pair[1].decompress(obj)
    teacher,prior,impact,_ = probe(model,raw,decoded,echo(tok,seq))
    assert torch.isfinite(impact).all()
    archives = {"coded":(obj,wire)}
    for k,weights in (("signed",impact),("absolute",impact.abs())):
        extra = packet(raw,weights)
        archives[k] = transmit((obj,extra))
        assert archives[k][1]>wire
    return raw,archives


@torch.no_grad()
def evaluate(model,tok,kind,entries,raw,dec,archives,row):
    source = facts if kind=="facts" else prompts
    req = source.request(tok,entries)
    teacher = score(model,raw,req)
    correct = (teacher.argmax(-1)==req[-1]).view(-1,source.T)
    row["full"] += int(correct.all(1).sum())
    for name,(obj,wire) in archives.items():
        result = dec.decompress(obj) if name=="coded" else receive(dec,obj)
        lp = score(model,result,req)
        kl = (teacher.exp()*(teacher-lp)).sum(-1)
        assert kl.isfinite().all()
        ok = correct & (lp.argmax(-1)==req[-1]).view(-1,source.T)
        m = row.setdefault(name,dict(spans=0,tokens=0,kl=0.,wire=0))
        m["spans"] += int(ok.all(1).sum())
        m["tokens"] += int(ok.sum())
        m["kl"] += float(kl.mean())/COUNT
        m["wire"] += wire
        m["ratio"] = N*147456*COUNT/m["wire"]
        del result,lp


def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal" and (SRC/"compress.py").read_bytes()==control(352)
    for name,digest in (("assets.pt",ASSET),("compress.py",CODE)):
        assert hashlib.sha256((SRC/name).read_bytes()).hexdigest()==digest
    model,tok = prompts.load()
    versions = [w._version for w in model.parameters()]
    data = clean_data(tok,1760,COUNT,781)+facts.examples(tok,COUNT,782)
    assert len({tuple(d[1]) for d in data})==3*COUNT
    sha = hashlib.sha256(str(data).encode()).hexdigest()
    pair = get_codecs(SRC,model,tok)
    report,worst = {},0.
    for i,(kind,seq,tags) in enumerate(data):
        tick = time.monotonic()
        raw,archives = encode(model,tok,pair,seq)
        row = report.setdefault(kind,dict(full=0))
        evaluate(model,tok,kind,tags,raw,pair[1],archives,row)
        worst = max(worst,time.monotonic()-tick)
        del raw,archives
        print(i,kind,[row[k]["spans"] for k in ("coded","signed","absolute")],flush=True)
    def diff(name,metric):
        return sum(v[name][metric]-v["coded"][metric] for v in report.values())
    advance = [name for name in ("signed","absolute") if diff(name,"kl")<0 and diff(name,"spans")>=2
               and report["facts"][name]["spans"]>=report["facts"]["coded"]["spans"]]
    harness.check_hooks(model)
    assert [w._version for w in model.parameters()]==versions and all(w.grad is None for w in model.parameters())
    meta = dict(corpus=sha,report=report,advance=advance,gpu=torch.cuda.get_device_name(),worst=worst,
                seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()/2**30)
    (OUT/"probe.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(report,advance,flush=True)


if __name__=="__main__":
    main()
