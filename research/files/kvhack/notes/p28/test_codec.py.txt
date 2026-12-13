import subprocess
import sys
from pathlib import Path

import torch
from loop import serialize, v28


def test_cold_interpolation(tmp_path):
    torch.manual_seed(11)
    kv=[tuple(torch.randn(1,2,2048,128).bfloat16() for _ in range(2)) for _ in range(2)]
    outputs=v28.encode(kv,["drop","affine","local"])
    assert torch.equal(outputs["affine"]["packed"],outputs["local"]["packed"])
    for arm,data in outputs.items():
        pairs=v28.decode(data)
        assert len(pairs)==len(kv)
        assert data["where"].unique().numel()==data["where"].numel()
        for original,decoded in zip(kv,pairs):
            for x,y in zip(original,decoded):
                assert torch.isfinite(y).all() and torch.equal(x[:,:,:4],y[:,:,:4])
                assert (x.shape==y.shape)==(arm!="drop")
        assert len(serialize(data)) < sum(x.numel()*2 for pair in kv for x in pair)/120
    wire=tmp_path/"wire.pt"
    out=tmp_path/"out.pt"
    wire.write_bytes(serialize(outputs["affine"]))
    code="""import torch,sys
sys.path.insert(0,sys.argv[1])
from v28 import KVCompressor
torch.save(KVCompressor(None,None).decompress(torch.load(sys.argv[2],weights_only=True)),sys.argv[3])"""
    subprocess.run([sys.executable,"-c",code,str(Path(v28.__file__).parent),str(wire),str(out)],check=True)
    for a,b in zip(v28.decode(outputs["affine"]),torch.load(out,weights_only=True)):
        for x,y in zip(a,b):
            assert torch.equal(x,y)


def test_rotation_and_identical_content():
    pos=torch.arange(4,260)
    x=torch.randn(2,256,128)
    assert torch.allclose(x,v28.rotate(v28.rotate(x,pos,True),pos),atol=1e-6)
    zeros=torch.zeros(1,2,260,128)
    indices=v28.sketch_indices([(zeros,zeros)],pos,16)
    assert len(indices.unique())==len(indices)
    for obj in v28.encode([(zeros,zeros)],["local","affine"]).values():
        assert all((x==0).all() for pair in v28.decode(obj) for x in pair)
