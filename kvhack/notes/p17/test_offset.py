import io
import subprocess
import sys
from pathlib import Path
import torch
import offset


def test_constant_pre_rotary_keys_and_values_and_cold_decoder(tmp_path):
    length, h = 210, 2
    ids = torch.arange(length)[None].expand(h,-1)
    x = torch.arange(h*16).reshape(h,1,16).float().expand(h,length,16)
    key = offset.wire.rotate(x, ids)
    keep = torch.ones(h,length,dtype=torch.bool)
    keep[0, 10:60] = False
    keep[1, 45:95] = False
    data = offset.pack({0:(None, key, x)}, {0:{"keep":keep}})
    n, [(k,v)] = offset.unpack(data)
    assert n == length and k.shape == (1, h, 160, 16)
    expected = key[keep].view(h,160,16).clone()
    expected[:, :4] = expected[:, :4].half().float()
    torch.testing.assert_close(k[0], expected.bfloat16().float(), atol=1.e-5, rtol=.008)
    torch.testing.assert_close(v[0], x[:,:160])
    path = tmp_path/'archive.pt'
    path.write_bytes(data)
    code = """import offset,sys
n, [(k, v)] = offset.unpack(open(sys.argv[1], "rb").read())
assert "transformers" not in sys.modules
print(n, float(k.sum()), float(v.sum()))"""
    r = subprocess.run([sys.executable,"-c",code,str(path)], cwd=Path(__file__).parent, check=True,
                       text=True, capture_output=True)
    assert list(map(float, r.stdout.split())) == [n, float(k.sum()), float(v.sum())]


def test_means_exclude_sinks_and_dropped_rows():
    k, v = torch.randn(2,2,140,16)
    keep = torch.ones(2,140,dtype=torch.bool)
    keep[:, 7:45] = False
    v[:, :4] = 1000.
    v[:, 7:45] = -1000.
    pre, masks = {0:(None,k,v)}, {0:{"keep":keep}}
    before = v.clone()
    raw = offset.pack(pre,masks)
    _, [((idx,_), means)] = torch.load(io.BytesIO(raw),weights_only=True)
    torch.testing.assert_close(means[1],v[torch.arange(2)[:,None],idx.long()].mean(1).half())
    assert torch.equal(v,before)
    v[:, 7:45] += 999.
    assert offset.pack(pre,masks) == raw
