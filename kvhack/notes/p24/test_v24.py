import io
from pathlib import Path
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"solutions"))
from v24 import KVCompressor, angles, pack_bits, rotate, unpack_bits


@pytest.mark.parametrize("bits", [1, 3, 7, 8, 9, 12])
def test_indices(bits):
    for n in (1, 7, 8, 9, 1009):
        x = torch.randint(1 << bits, (3, n))
        assert torch.equal(x, unpack_bits(pack_bits(x, bits), x.shape))


@pytest.mark.parametrize("n", [1, 4, 5, 8, 113, 997])
def test_roundtrip(n):
    x = torch.randn(1, 3, n, 16).bfloat16()
    enc = KVCompressor(None, None)
    archive = enc.compress([(x, x), (x, x)], None, {})
    f = io.BytesIO()
    torch.save(archive, f)
    f.seek(0)
    decoded = KVCompressor(None, None).decompress(torch.load(f, weights_only=True))
    assert len(decoded) == 2
    for k,v in decoded:
        assert k.shape == v.shape == x.shape
        assert torch.isfinite(k).all() and torch.isfinite(v).all()
        assert torch.equal(k[:, :, :4], x[:, :, :4]) and torch.equal(v[:, :, :4], x[:, :, :4])


def test_fresh_decoder(tmp_path):
    torch.manual_seed(4)
    x = torch.randn(1, 2, 513, 32).bfloat16()
    codec = KVCompressor(None, None)
    data = codec.compress([(x, x)], None, {})
    wire = tmp_path/"wire.pt"
    out = tmp_path/"out.pt"
    torch.save(data, wire)
    code = """import sys, torch
sys.path.insert(0,sys.argv[1])
from v24 import KVCompressor
torch.save(KVCompressor(None,None).decompress(torch.load(sys.argv[2],weights_only=True)),sys.argv[3])
"""
    subprocess.run([sys.executable, "-c", code, sys.path[0], wire, out], check=True)
    for a,b in zip(codec.decompress(data)[0], torch.load(out, weights_only=True)[0]):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def test_original_positions():
    x = torch.randn(3, 900, 128)
    c,s = angles(900, 128, x.device)
    assert torch.allclose(x, rotate(rotate(x,c,s),c,-s), atol=2e-6)
