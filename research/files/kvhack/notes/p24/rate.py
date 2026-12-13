"""Serialize actual dictionaries and all side data. Tensor contents cannot affect archive lengths."""
import io
import json
from pathlib import Path
import sys
import time

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"solutions"))
from v24 import KVCompressor


def measure(n):
    torch.manual_seed(n)
    start = time.monotonic()
    # Storage lengths are shape-only. Fit one layer, materialize 36 entire layers with no sharing.
    k,v = (torch.randn(1,8,n,128, dtype=torch.bfloat16) for _ in range(2))
    codec = KVCompressor(None,None)
    layer = codec.compress([(k,v)], None, {})
    a,b = codec.decompress(layer)[0]
    assert a.shape == b.shape == k.shape
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    wire = {}
    for key,value in layer.items():
        if key == "length":
            wire[key] = value
        elif key in ("labels", "codes"):
            assert value.numel() % value.shape[0] == 0
            wire[key] = value.repeat(1,36)
        else:
            wire[key] = torch.cat([value]*36)
    stream = io.BytesIO()
    torch.save(wire, stream)
    raw = 147456*n
    return dict(n=n, raw=raw, archive=stream.tell(), ratio=raw/stream.tell(),
                fields={k:t.nbytes for k,t in wire.items() if k != "length"}, seconds=time.monotonic()-start)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for n in (4096,8192,16384):
        print(json.dumps(measure(n)), flush=True)
