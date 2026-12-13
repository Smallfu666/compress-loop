"""Independent geometric test. No ratio claim and no use of actual questions for fitting."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import harness,N,score,REV
from notes.p72 import ordinal
from notes.p75 import facts
from solutions.v51 import rope,rope_cos_sin

ARMS = ("projected","sphere","ellipsoid")


def split(k,rot):
    x = k[0,:,1:].transpose(0,1).float()
    return rope(x,rot[0][1:],rot[1][1:],inverse=True).transpose(0,1)


def sample(model,seq):
    harness.ST.update(mode="prefill",W=128,queries={},masks={})
    return prefill(model,seq)


def train(model,data,rot):
    cov = torch.zeros(36,8,128,128,device="cuda",dtype=torch.float64)
    gram = torch.zeros_like(cov)
    total = torch.zeros_like(cov[:,:,:,0])
    for _,seq,_ in data:
        raw = sample(model,seq)
        for l,(k,_) in enumerate(raw):
            x = split(k,rot)
            total[l] += x.sum(1)
            cov[l] += x.transpose(1,2) @ x
            y = x.square()
            gram[l] += y.transpose(1,2) @ y
        del raw
    samples = len(data)*(N-1)
    cov /= samples
    gram /= samples
    mean = total/samples
    e = cov.diagonal(dim1=-2,dim2=-1).clone().clamp_min(1e-7)
    # Standardize the squared features, fit sum_i a_i k_i^2=1 on training only.
    m = gram/(e.unsqueeze(-1)*e.unsqueeze(-2))
    m.diagonal(dim1=-2,dim2=-1).add_(.0001)
    a = torch.linalg.solve(m,torch.ones_like(e).unsqueeze(-1)).squeeze(-1).clamp_min(0)
    ell = a/a.sum(-1,keepdim=True).clamp_min(1e-10)/e
    sphere = 1/e.sum(-1,keepdim=True)
    cov -= mean.unsqueeze(-1)*mean.unsqueeze(-2)
    scale = cov.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True).clamp_min(1e-10).sqrt()
    axes = torch.linalg.eigh(cov.float()).eigenvectors[:,:,:,-80:].contiguous()
    return mean.float(),axes,scale.float(),sphere.float(),ell.float()


def evaluate(model,tok,sample_data,weight,rot):
    report = {}
    mean,axes,std,sphere,ell = weight
    for kind,seq,tags in sample_data:
        raw = sample(model,seq)
        queries = [harness.ST["queries"][l] for l in range(36)]
        group = report.setdefault(kind,dict(full=0,count=0))
        group["count"] += 1
        src = facts if kind=="facts" else ordinal
        req = src.request(tok,tags)
        base = score(model,raw,req)
        ok = (base.argmax(-1)==req[-1]).view(src.Q,src.T)
        group["full"] += int(ok.all(1).sum())
        caches = {name:[] for name in ARMS}
        total = torch.zeros(3,3,device="cuda")
        for l,((k,v),q) in enumerate(zip(raw,queries)):
            x = split(k,rot)
            u = axes[l]
            scale = std[l,:,None,:]*.45
            z = (x-mean[l,:,None,:]) @ u
            recon = ((z/scale).round()*scale) @ u.transpose(1,2)+mean[l,:,None,:]
            def attention(keys):
                qq = q[0,:,::4].reshape(8,-1,128).float()
                s = qq @ keys[0,:,:-128].float().transpose(1,2)/128**.5
                return s.softmax(-1) @ v[0,:,:-128].float()
            ref = attention(k)
            for j,(name,metric) in enumerate(zip(ARMS,(None,sphere,ell))):
                y = recon
                if metric is not None:
                    gain = (y.square()*metric[l,:,None,:]).sum(-1,keepdim=True).clamp_min(1e-6).rsqrt()
                    y = y*gain.clamp(.9,1.1)
                actual = k.clone()
                actual[0,:,1:] = rope(y.transpose(0,1),rot[0][1:],rot[1][1:]).transpose(0,1)
                caches[name].append((actual,v))
                total[j,0] += (attention(actual)-ref).square().mean()
                total[j,1] += (x-y).square().mean()
                total[j,2] += ((x.square()*ell[l,:,None,:]).sum(-1)-1).abs().mean()
        for name,sums in zip(ARMS,(total/36).tolist()):
            lp = score(model,caches[name],req)
            hit = (lp.argmax(-1)==req[-1]).view_as(ok) & ok
            kl = (base.exp()*(base-lp)).sum(-1).mean()
            row = group.setdefault(name,dict(kl=0.,attention=0.,mse=0.,spans=0,tokens=0,geometry=0.))
            row["kl"] += float(kl)
            row["attention"] += sums[0]
            row["mse"] += sums[1]
            row["geometry"] += sums[2]
            row["spans"] += int(hit.all(1).sum())
            row["tokens"] += int(hit.sum())
        print(kind,group["count"],flush=True)
        del caches,raw,queries
        harness.check_hooks(model)
    for group in report.values():
        for name in ARMS:
            for key in ("kl","attention","mse","geometry"):
                group[name][key] /= group["count"]
    return report


@torch.no_grad()
def main():
    tick = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    tok = harness.AutoTokenizer.from_pretrained(harness.MODEL,revision=REV,local_files_only=True)
    model = harness.AutoModelForCausalLM.from_pretrained(harness.MODEL,revision=REV,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="kvh",device_map="cuda").eval()
    initial = [p._version for p in model.parameters()]
    training = ordinal.records(tok,4,981)+facts.examples(tok,4,982)
    held = ordinal.records(tok,6,983)+facts.examples(tok,6,984)
    assert len({tuple(t[1]) for t in training+held})==30
    rot = rope_cos_sin(N,128,"cuda")
    weight = train(model,training,rot)
    report = evaluate(model,tok,held,weight,rot)
    assert initial==[p._version for p in model.parameters()]
    def delta(key):
        return sum(row["ellipsoid"][key]-row["projected"][key] for row in report.values())
    passed = delta("attention")<0 and delta("kl")<0 and delta("spans")>=0
    result = dict(report=report,passed=passed,corpus=hashlib.sha256(str(training+held).encode()).hexdigest(),
                  gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-tick)
    Path("out/summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("pass",passed,flush=True)


if __name__=="__main__":
    main()
