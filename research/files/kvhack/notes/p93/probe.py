"""Test the packed D4 symbol stream before fitting any response correction."""
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from notes.p51.fit import prefill
from notes.p54.probe import N,OUT,harness
from notes.p56.fit import transmit
from notes.p61.clean import clean_data
from notes.p61.prompts import load
from notes.p75 import facts
from notes.p77.transfer import PACK,verify
from notes.p93.lattice import nearest,pack,unpack
from solutions.v51 import bits
from solutions.tcoder import encode,decode

COUNT = 4


def unit():
    torch.manual_seed(930)
    for scale in (.1,1.,31.,1000.):
        x = (torch.randn(64,37,device="cuda")*scale)[:,2:34]
        assert not x.is_contiguous()
        # Rounding a single coordinate of the unconstrained optimum gives the closest parity point.
        q = nearest(x)
        p = pack(q)
        assert torch.equal(unpack(p),q) and q.shape==p.shape==x.shape and p.dtype==q.dtype==torch.int32
        blocks = q.reshape(-1,4)
        assert not bool((blocks.sum(1)%2).any())
        raw = x.reshape(-1,4).double()
        shifts = torch.tensor(list(itertools.product((-1,0,1),repeat=4)),device="cuda")
        trial = raw.round()[:,None,:]+shifts
        err = (trial-raw[:,None,:]).square().sum(2)
        err.masked_fill_(trial.sum(2)%2!=0,float("inf"))
        assert torch.allclose((blocks-raw).square().sum(1),err.min(1).values,rtol=1e-10,atol=1e-10)
        expected = q.view(64,8,4).transpose(1,2).clone()
        expected[:,-1] = torch.div(expected[:,-1],2,rounding_mode="floor")
        assert torch.equal(expected.flatten(1),p)
    half = torch.arange(-64,64,device="cuda").view(4,32)+.5
    assert torch.equal(unpack(pack(nearest(half))),nearest(half))


def quantize(x,step,lattice):
    q = nearest(x/step) if lattice else (x/step).round().int()
    p = pack(q) if lattice else q
    if lattice:
        assert torch.equal(unpack(p),q)
    loss = (q.float()*step-x).square().mean()
    return p,float(loss)


def wire(p):
    cols = p.shape[1]
    g = torch.arange(cols//8,dtype=torch.int32,device=p.device).repeat_interleave(p.shape[0]*8)
    symbols = p.T.contiguous().flatten()
    blob = encode(symbols,g,cols//8,streams=4096)
    got,nbytes = transmit({k:x.cpu() if torch.is_tensor(x) else x for k,x in blob.items()})
    restored = decode({k:x.cuda() if torch.is_tensor(x) else x for k,x in got.items()},g)
    assert torch.equal(restored.int(),symbols)
    return nbytes


def run(codes):
    rough = torch.cat([a for k,v,c in codes for a in (k,v-k@c)],1)
    sample = rough[::max(1,(N-1)//1536)].T.contiguous()
    lo,hi = .05,32.
    for _ in range(10):
        mid = (lo*hi)**.5
        if bits(sample,mid)>8*(326-171000/N):
            lo = mid
        else:
            hi = mid
    leading = torch.cat([a for b in (0,1536)
                            for a in (rough[:,b:b+256],rough[:,b+1024:b+1152])],1)
    scalar,base = quantize(leading,hi,False)
    budget = wire(scalar)
    # Match the measured rANS wire length, not an assumed one-bit saving.
    low,high = .6,1.45
    best = None
    for i in range(9):
        mul = high if i==0 else (low+high)/2
        p,mse = quantize(leading,hi*mul,True)
        cost = wire(p)
        if cost<=budget:
            best = (cost,mse,mul)
            high = mul
        else:
            low = mul
    assert best and best[0]<=budget
    return dict(scalar=budget,packed=best[0],mse0=base,mse1=best[1],factor=best[2],gain=1-best[1]/base)


@torch.no_grad()
def main():
    start = time.monotonic()
    assert harness.PROTOCOL=="agnostic:mask=normal"
    unit()
    verify()
    model,tok = load()
    codec = harness.load_solution(str(PACK/"compress.py"),None,None)
    data = clean_data(tok,2790,COUNT,931)+facts.examples(tok,COUNT,932)
    assert len({tuple(s) for _,s,_ in data})==3*COUNT
    report = {}
    for kind,seq,_ in data:
        raw = prefill(model,seq)
        row = run(codec.analyze(raw))
        del raw
        report.setdefault(kind,[]).append(row)
        print(kind,row,flush=True)
    gains = {k:sum(row["gain"] for row in rows)/COUNT for k,rows in report.items()}
    assert all(len(v)==COUNT for v in report.values())
    meta = dict(report=report,gains=gains,unit=True,passed=min(gains.values())>0,
                corpus=hashlib.sha256(str(data).encode()).hexdigest(),gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start)
    (OUT/"probe.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(gains,flush=True)


if __name__=="__main__":
    main()
