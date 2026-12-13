import io
from pathlib import Path
import subprocess
import sys

import torch
import loop
from loop import v26


def test_fresh_read(tmp_path):
    memory = [(torch.randn(1,3,77,128),torch.randn(1,3,77,128)) for _ in range(2)]
    data = v26.pack(memory)
    wire = tmp_path/"wire.pt"
    result = tmp_path/"out.pt"
    torch.save(data,wire)
    code = """import sys, torch
sys.path.insert(0,sys.argv[1])
from v26 import KVCompressor
torch.save(KVCompressor(None,None).decompress(torch.load(sys.argv[2],weights_only=True)),sys.argv[3])
"""
    subprocess.run([sys.executable,"-c",code,str(Path(v26.__file__).parent),wire,result],check=True)
    decoded = torch.load(result,weights_only=True)
    assert len(decoded)==len(memory)
    for a,b,c in zip(memory,v26.unpack(data),decoded):
        for x,y,z in zip(a,b,c):
            assert torch.equal(y,z) and y.shape==x.shape
            assert torch.equal(z[:,:,:4],x[:,:,:4].bfloat16())


def test_capacity_and_scoring():
    for n in (4096,8192,16384):
        x = torch.zeros(1,8,v26.capacity(n),128)
        f=io.BytesIO()
        torch.save(v26.pack([(x,x)]*36), f)
        assert 147456*n / f.tell()>120
        ids=torch.arange(n)[None]
        summary=v26.summarize(ids,v26.capacity(n)-4)
        assert summary.numel()==v26.capacity(n)-4 and (summary.diff()>0).all()
    r=dict(raw=121,bytes={"recent":1,"soft":1},scores={"full":[1]*6,"recent":[1,1],"soft":[1]})
    assert "quality" in loop.decide([r],["recent","soft"])["soft"]["failures"]


def test_phase():
    x=torch.randn(1,2,16,128)
    assert torch.allclose(x,v26.phase_shift(v26.phase_shift(x,47),-47),atol=1e-6)
