import subprocess
import sys
from pathlib import Path

import torch
import wire


def fixture():
    g = torch.Generator().manual_seed(18)
    key, val = torch.randn(2, 2, 210, 16, generator=g)
    mask = torch.ones(2, 210, dtype=torch.bool)
    mask[0, 12:45] = False
    mask[1, 32:65] = False
    return {0:(None,key,val)}, {0:{"keep":mask}}


def test_rope_inverse_at_distant_positions():
    ids = torch.tensor([[1, 5432, 16000], [0, 1241, 16384]])
    k = torch.randn(2,3,128)
    torch.testing.assert_close(wire.rotate(wire.rotate(k,ids),ids,True), k, atol=1e-6, rtol=1e-6)


def test_geometry_sinks_and_quantized_values():
    pre, masks = fixture()
    n, [(key, val)] = wire.unpack(wire.pack(pre,masks))
    assert n == 210 and key.shape == val.shape == (1, 2, 177, 16)
    for new, orig in zip((key, val), pre[0][1:]):
        assert torch.isfinite(new).all()
        torch.testing.assert_close(new[0,:,:4],orig[:,:4].half().bfloat16().float())
    for h in range(2):
        rows = pre[0][2][h][masks[0]["keep"][h]][4:]
        rms = rows.square().mean(0).sqrt().half().float()
        scale = rms.repeat(len(rows),1)*1.5
        scale[-64:] *= .5
        expected = ((rows/scale).round()*scale).bfloat16().float()
        torch.testing.assert_close(val[0,h,4:],expected)


def test_decoder_in_clean_process(tmp_path):
    blob = wire.pack(*fixture())
    saved = tmp_path/"archive.pt"
    saved.write_bytes(blob)
    code = """import sys, wire
n, [(k, v)] = wire.unpack(open(sys.argv[1], "rb").read())
assert "transformers" not in sys.modules and n == 210 and k.shape == v.shape == (1,2,177,16)
print(float(k.sum()), float(v.sum()))"""
    r = subprocess.run([sys.executable, "-c", code, str(saved)], cwd=Path(__file__).parent,
                       text=True, capture_output=True, check=True)
    _, [(k,v)] = wire.unpack(blob)
    assert list(map(float,r.stdout.split())) == [float(k.sum()),float(v.sum())]
